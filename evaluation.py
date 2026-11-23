#comparing repair candidates on paired development splits


from math import isfinite
from statistics import mean
from time import perf_counter


MAX_HOLDOUT_LOSS_PP=2.0
ROUNDING_TOLERANCE_PP=1e-9
NO_EDITS=(False, False)


from math import isfinite
from statistics import mean
from time import perf_counter


MAX_HOLDOUT_LOSS_PP = 2.0
ROUNDING_TOLERANCE_PP = 1e-9
NO_EDITS = (False, False)


class CaseEvaluator:
    """Score one benchmark condition using the caller's evaluate_case function.

    Pass a mapping from split seed to the development partitions for one
    dataset. The original fit is reused as the reference for every candidate.
    Use the same partitions throughout the lifetime of this evaluator.
    """

    def __init__(self, score_case, *, condition, partitions_by_seed):
        if not partitions_by_seed:
            raise ValueError("Supply at least one development split.")

        self._score_case=score_case
        self._condition=condition
        self._partitions_by_seed=dict(partitions_by_seed)
        self._originals={
            seed:self._fit_and_audit(partitions, NO_EDITS)
            for seed, partitions in self._partitions_by_seed.items()
        }
        self.original_clean = all(run["trace_clean"] for run in self._originals.values())

    #return unrepaired fit so the checker can inspect its row IDs
    def original_fit(self, split_seed):
        return self._originals[split_seed]["fitted"]


    def _fit_and_audit(self, partitions, edits):
            restrict_selector, restrict_oversampling = edits
            started=perf_counter()
            metrics, fitted=self._score_case(
                partitions,
                self._condition,
                restrict_selector=restrict_selector,
                restrict_oversampling=restrict_oversampling,
            )
            train_ids=partitions["train"][0].index
            selector_training_only=bool(
                len(fitted.selector_fit_ids) and fitted.selector_fit_ids.isin(train_ids).all()
            )
            oversampling_training_only=bool(
                len(fitted.classifier_source_ids)
                and fitted.classifier_source_ids.isin(train_ids).all()
            )
            return {
                "metrics":metrics,
                "fitted":fitted,
                "selector_training_only":selector_training_only,
                "oversampling_training_only":oversampling_training_only,
                "trace_clean":selector_training_only and oversampling_training_only,
                "runtime_s":perf_counter() - started,
            }

    def evaluate(self, edits):
        """Evaluate one repair against the original pipeline on every paired split."""
        # The flags are ordered as feature selection first, oversampling second.
        restrict_selector, restrict_oversampling = edits
        if any(
            flag not in (False, True)
            for flag in (restrict_selector, restrict_oversampling)
        ):
            raise ValueError("The two repair flags must be booleans or binary values.")

        #normalize search candidates that use 0 and 1 to boolean flags, and compare candidate and its cached original on same split
        edits = (bool(restrict_selector), bool(restrict_oversampling))
        per_seed = {}
        for seed, partitions in self._partitions_by_seed.items():
            per_seed[seed] = self._evaluate_split(seed, partitions, edits)
        #average the paired score changes, check row traces, apply acceptance rules and record why a candidate was rejected
        summary = self._summarize_splits(per_seed)
        status, rejection_reasons = self._check_acceptance(summary)
        # A cached original contributes zero candidate runtime.
        runtime_s = sum(
            split["candidate_runtime_s"] for split in per_seed.values()
        )
        #keep both the per-seed details and the summary used to rank candidates
        return {
            "edits": edits,
            "per_seed": per_seed,
            **summary,
            "accepted": status == "accepted",
            "status": status,
            "rejection_reasons": rejection_reasons,
            "runtime_s": runtime_s,
        }

    
    def _evaluate_split(self, seed, partitions, edits):
        #compare one candidate with its original fit on the same split
        original=self._originals[seed]
        candidate=original if edits == NO_EDITS else self._fit_and_audit(partitions, edits)
        original_metrics=original["metrics"]
        candidate_metrics=candidate["metrics"]
        holdout_change_pp=100*(candidate_metrics["holdout_balanced_accuracy"]-original_metrics["holdout_balanced_accuracy"])
        return {
            "original_metrics": original_metrics.copy(),
            "candidate_metrics": candidate_metrics.copy(),
            "candidate_fit": candidate["fitted"],
            "selector_training_only": candidate["selector_training_only"],
            "oversampling_training_only": candidate["oversampling_training_only"],
            "trace_clean": candidate["trace_clean"],
            "gap_reduction_pp": original_metrics["gap_pp"] - candidate_metrics["gap_pp"],
            "holdout_change_pp": holdout_change_pp,
            "original_runtime_s": original["runtime_s"],
            "candidate_runtime_s": 0.0 if edits == NO_EDITS else candidate["runtime_s"],
        }

    @staticmethod
    def _summarize_splits(per_seed):
        #compute paired means, actual edit count, and trace result
        measurements = per_seed.values()
        #actual edit flags come from the same benchmark condition on every split
        edit_count = next(iter(measurements))["candidate_metrics"]["edit_count"]
        return {
            "mean_gap_reduction_pp": mean(split["gap_reduction_pp"] for split in measurements),
            "mean_holdout_change_pp": mean(split["holdout_change_pp"] for split in measurements),
            "edit_count": edit_count,
            "trace_clean": all(split["trace_clean"] for split in measurements),
        }

    def _check_acceptance(self, summary):
        """Return the repair status and any rejection reasons."""
        if self.original_clean:
            return "original_clean", ()

        rejection_reasons = []
        if not summary["trace_clean"]:
            rejection_reasons.append("leak_remains")
        if summary["mean_gap_reduction_pp"] <= ROUNDING_TOLERANCE_PP:
            rejection_reasons.append("no_gap_improvement")
        if summary["mean_holdout_change_pp"] < -MAX_HOLDOUT_LOSS_PP - ROUNDING_TOLERANCE_PP:
            rejection_reasons.append("holdout_loss_exceeds_limit")
        status = "rejected" if rejection_reasons else "accepted"
        return status, tuple(rejection_reasons)


def select_best_candidate(results, *, gap_tolerance_pp=0.0):
    """Choose an accepted repair, preferring fewer edits inside the gap tie range."""
    if not isfinite(gap_tolerance_pp) or gap_tolerance_pp < 0:
        raise ValueError("The gap tie tolerance must be finite and nonnegative.")

    accepted=[result for result in results if result["accepted"]]
    if not accepted:
        return None

    best_gap=max(result["mean_gap_reduction_pp"] for result in accepted)
    tie_range=gap_tolerance_pp + ROUNDING_TOLERANCE_PP
    tied=[
        result for result in accepted
        if best_gap - result["mean_gap_reduction_pp"] <= tie_range
    ]
    best_candidate = min(
        tied,
        key=lambda result: (
            result["edit_count"],
            -result["mean_gap_reduction_pp"],
            result["edits"],
        ),
    )
    return best_candidate