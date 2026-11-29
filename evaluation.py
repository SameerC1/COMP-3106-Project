#compare repair candidates on paired development splits
from math import isfinite
from numbers import Real
from statistics import mean
from time import perf_counter

import pandas as pd

from pipelines import REPAIR_GENES
from repair_rules import detect_leaks


MAX_HOLDOUT_LOSS_PP=2.0
ROUNDING_TOLERANCE_PP=1e-9
NO_EDITS=(False, False)
GAP_MODES=("structural_holdout", "signed", "absolute")
LEGACY_MODES=("signed", "absolute")


class CaseEvaluator:
    """Score one benchmark condition with the caller's evaluate_case.

    structural_holdout (default): accept if every split is leak free and
    mean holdout loss is at most 2 pp. Gap reduction uses absolute gaps and
    only ranks candidates. signed/absolute: legacy pilot rules, which also
    require the mean gap reduction to beat gap_improvement_tolerance_pp.
    gene_count is 2 (selector, oversampling) or 4 (adds duplicates, scaler).
    """

    def __init__(self, score_case, *, condition, partitions_by_seed,
                 gap_mode="structural_holdout", gap_improvement_tolerance_pp=0.0,
                 gene_count=2):
        tol=gap_improvement_tolerance_pp
        if not partitions_by_seed:
            raise ValueError("Supply at least one development split.")
        if gap_mode not in GAP_MODES:
            raise ValueError(f"gap_mode must be one of {GAP_MODES}.")
        if isinstance(tol, bool) or not isinstance(tol, Real) or not isfinite(tol) or tol < 0:
            raise ValueError("Gap improvement tolerance must be finite and nonnegative.")
        if isinstance(gene_count, bool) or gene_count not in (2, 4):
            raise ValueError("gene_count must be 2 or 4.")

        self.gap_mode=gap_mode
        self.gap_improvement_tolerance_pp=tol
        self.gene_count=gene_count
        self.zero=(False,) * gene_count
        self._score=score_case
        self._cond=condition
        self._parts=dict(partitions_by_seed)
        self._orig={s: self._fit(p, self.zero) for s, p in self._parts.items()}
        self.original_clean=all(r["trace_clean"] for r in self._orig.values())

    @property
    def legacy(self):
        #the runner applies its gap tie range only in legacy modes
        return self.gap_mode in LEGACY_MODES

    def original_fit(self, seed):
        return self._orig[seed]["fitted"]

    def original_flags(self, seed):
        return set(self._orig[seed]["flags"])

    def _flags(self, fit, parts):
        if self.gene_count==2:
            return set(detect_leaks(fit, parts["train"][0].index))
        #four genes: audit against the effective training rows
        train=pd.Index(fit.train_ids)
        flags=set(detect_leaks(fit, train))
        if len(fit.duplicate_overlap_ids):
            flags.add("duplicates")
        if fit.scaler is not None:
            ids=fit.scaler_fit_ids
            ok=(ids is not None and pd.Index(ids).is_unique
                  and len(ids)==len(train) and pd.Index(ids).isin(train).all())
            if not ok:
                flags.add("scaler")
        return flags

    def _fit(self, parts, edits):
        t0=perf_counter()
        metrics, fit=self._score(parts, self._cond, **dict(zip(REPAIR_GENES, edits)))
        flags=self._flags(fit, parts)
        return {
            "metrics": self._count_edits(metrics, edits),
            "fitted": fit,
            "flags": flags,
            "selector_training_only": "selector" not in flags,
            "oversampling_training_only": "oversampling" not in flags,
            "trace_clean": not flags,
            "runtime_s": perf_counter() - t0,
        }

    def _count_edits(self, metrics, edits):
        #agreed rule counts every enabled gene
        #legacy modes keep the old count of edits that change the pipeline
        m=dict(metrics)
        if self.legacy:
            m["edit_count"]=m.get("legacy_edit_count", m.get("edit_count", sum(edits)))
        else:
            m["edit_count"]=sum(edits)
        return m

    def evaluate(self, edits):
        #genes follow pipelines.REPAIR_GENES order, 0/1 allowed
        edits=tuple(edits)
        if len(edits)!=self.gene_count or any(b not in (False, True) for b in edits):
            raise ValueError(f"Expected {self.gene_count} binary repair genes.")
        edits=tuple(map(bool, edits))
        per_seed={s: self._split(s, p, edits) for s, p in self._parts.items()}
        summary=self._summarize(per_seed)
        status, reasons=self._accept(summary)
        return {
            "edits": edits,
            "per_seed": per_seed,
            **summary,
            "gap_mode": self.gap_mode,
            "gap_improvement_tolerance_pp": self.gap_improvement_tolerance_pp,
            "accepted": status=="accepted",
            "status": status,
            "rejection_reasons": reasons,
            "runtime_s": sum(sp["candidate_runtime_s"] for sp in per_seed.values()),
        }

    def _split(self, seed, parts, edits):
        #compare a candidate with its cached original on the same split
        orig=self._orig[seed]
        is_orig=edits==self.zero
        cand=orig if is_orig else self._fit(parts, edits)
        om, cm=orig["metrics"], cand["metrics"]
        og, cg=om["gap_pp"], cm["gap_pp"]
        if self.gap_mode!="signed":
            og, cg=abs(og), abs(cg)
        return {
            "original_metrics": om.copy(),
            "candidate_metrics": cm.copy(),
            "candidate_fit": cand["fitted"],
            "flags": set(cand["flags"]),
            "selector_training_only": cand["selector_training_only"],
            "oversampling_training_only": cand["oversampling_training_only"],
            "trace_clean": cand["trace_clean"],
            "structurally_clean": cand["trace_clean"],
            "gap_reduction_pp": og - cg,
            "holdout_change_pp": 100*(cm["holdout_balanced_accuracy"]-om["holdout_balanced_accuracy"]),
            "original_runtime_s": orig["runtime_s"],
            "candidate_runtime_s": 0.0 if is_orig else cand["runtime_s"],
        }

    @staticmethod
    def _summarize(per_seed):
        splits=list(per_seed.values())
        clean=all(sp["structurally_clean"] for sp in splits)
        return {
            "mean_gap_reduction_pp": mean(sp["gap_reduction_pp"] for sp in splits),
            "mean_holdout_change_pp": mean(sp["holdout_change_pp"] for sp in splits),
            "edit_count": splits[0]["candidate_metrics"]["edit_count"],
            "structurally_clean": clean,
            "trace_clean": clean,  #search callbacks use this name
        }

    def _accept(self, summary):
        """Return the repair status and any rejection reasons."""
        if self.original_clean:
            return "original_clean", ()
        reasons=[]
        if not summary["structurally_clean"]:
            reasons.append("leak_remains")
        if self.legacy and summary["mean_gap_reduction_pp"] <= (
                self.gap_improvement_tolerance_pp + ROUNDING_TOLERANCE_PP):
            reasons.append("no_gap_improvement")
        if summary["mean_holdout_change_pp"] < -MAX_HOLDOUT_LOSS_PP - ROUNDING_TOLERANCE_PP:
            reasons.append("holdout_loss_exceeds_limit")
        return ("rejected" if reasons else "accepted"), tuple(reasons)


def select_best_candidate(results, *, gap_tolerance_pp=0.0):
    """Choose an accepted repair, preferring fewer edits inside the gap tie range."""
    if not isfinite(gap_tolerance_pp) or gap_tolerance_pp < 0:
        raise ValueError("The gap tie tolerance must be finite and nonnegative.")
    ok=[r for r in results if r["accepted"]]
    if not ok:
        return None
    best=max(r["mean_gap_reduction_pp"] for r in ok)
    tied=[r for r in ok if best - r["mean_gap_reduction_pp"] <= gap_tolerance_pp + ROUNDING_TOLERANCE_PP]
    return min(tied, key=lambda r: (r["edit_count"], -r["mean_gap_reduction_pp"], r["edits"]))