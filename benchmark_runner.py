"""Run the foundation benchmark or compare repair methods on development splits."""

import json
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from data_splits import DEFAULT_SPLIT_SEED, SPLITS_DIR, get_partition, load_splits, split_filename
from dataset_loader import load_spambase, load_wdbc
from evaluation import CaseEvaluator, select_best_candidate
from pipelines import MODEL_SEED, REPAIR_GENES, fit_pipeline, repair_bits
from repair_rules import repair_edits


DATASETS={"wdbc": load_wdbc, "spambase": load_spambase}
#core leak order is selector then oversampling
CASES={
    "clean": (False, False),
    "feature_selection_leak": (True, False),
    "oversampling_leak": (False, True),
    "combined_leak": (True, True),
}
EXTRA_CASES={
    "duplicate_row_leak": (False, False, True, False),
    "scaler_leak": (False, False, False, True),
    "duplicates_scaler_leak": (False, False, True, True),
    "all_leaks": (True, True, True, True),
}


#write results beside this script
RESULTS_DIR=Path(__file__).resolve().parent/"results"
CONFIG_PATH=RESULTS_DIR.parent/"configs"/"benchmark.json"
SEARCH_METHOD_NAMES=("exhaustive", "random_search", "ga")
SEARCH_RESULT_FIELDS=(
    "edits", "accepted", "status", "trace_clean", "structurally_clean", "edit_count",
    "mean_gap_reduction_pp", "mean_holdout_change_pp",
)
OUTCOME_FIELDS=("structurally_clean", "accepted", "gap_mode", "gap_improvement_tolerance_pp")


def _case_bits(name):
    if name in CASES:
        return (*CASES[name], False, False)
    return EXTRA_CASES[name]


def _conditions(config):
    extra=config.get("extra_conditions", [])
    if not isinstance(extra, list) or any(not isinstance(n, str) or n not in EXTRA_CASES for n in extra):
        raise ValueError(f"extra_conditions must be a list drawn from {tuple(EXTRA_CASES)}.")
    if len(set(extra))!=len(extra):
        raise ValueError("extra_conditions contains a repeated condition.")
    return (*CASES, *extra)


def load_partitions(dataset):
    #load the default development split
    #use the same loader for every seed
    return load_partitions_by_seed(dataset, (DEFAULT_SPLIT_SEED,))[DEFAULT_SPLIT_SEED]


def load_partitions_by_seed(dataset, seeds):
    #load saved splits and check the reserved test fold
    #reuse the same data and row ids across seeds
    X, y, row_ids=DATASETS[dataset]()
    parts={}
    test_ref=None
    for seed in seeds:
        path=SPLITS_DIR/split_filename(dataset, seed)
        splits=load_splits(path, X, y, row_ids)

        #check test ids against the first split
        test_ids=set(splits.loc[splits["partition"].eq("final_test"), "row_id"])
        if test_ref is not None and test_ids!=test_ref:
            raise ValueError(f"Final-test membership differs in {path}.")
        test_ref=test_ids

        #pass only development partitions to the evaluator
        parts[seed]={
            name: get_partition(X, y, row_ids, splits, name)
            for name in ("train", "internal_val", "holdout_val")
        }
    return parts


def evaluate_case(partitions, condition, *, restrict_selector=False, restrict_oversampling=False,
                  drop_duplicates=False, restrict_scaler=False):
    #fit a condition on fixed development splits
    X_train, y_train=partitions["train"]
    X_val, y_val=partitions["internal_val"]
    X_hold, y_hold=partitions["holdout_val"]
    #retain leak flags for legacy scoring
    inj_sel, inj_over, dup, scale=_case_bits(condition)
    edits=repair_bits((restrict_selector, restrict_oversampling, drop_duplicates, restrict_scaler), 4)
    fix_sel=inj_sel and restrict_selector
    fix_over=inj_over and restrict_oversampling
    sel_leaks=inj_sel and not fix_sel
    over_leaks=inj_over and not fix_over
    fit=fit_pipeline(
        X_train, y_train, X_val, y_val, X_holdout=X_hold,
        feature_selection_leak=inj_sel, oversampling_leak=inj_over,
        duplicate_leak=dup, scaler_leak=scale, edits=edits,
    )
    #verify the selector fit sources
    train_ids=fit.train_ids
    val_ids=X_val.index
    dev_ids=train_ids.append(val_ids)
    exp_sel=dev_ids if sel_leaks else train_ids
    if not fit.selector_fit_ids.equals(exp_sel):
        raise RuntimeError("Selector fit rows do not match the condition's allowed sources.")

    #oversampling keeps the original rows first
    clf_ids=fit.classifier_source_ids
    exp_clf=dev_ids if over_leaks else train_ids
    if not clf_ids[:len(train_ids)].equals(train_ids):
        raise RuntimeError("Oversampling must preserve the original training rows and order.")
    if not clf_ids.isin(exp_clf).all():
        raise RuntimeError("A classifier training row came from an unexpected partition.")
    #validation copies should match the sampler leak
    val_copies=int(clf_ids.isin(val_ids).sum())
    if bool(val_copies)!=over_leaks:
        raise RuntimeError("Oversampling copied unexpected validation sources.")
    #score both variants on the same validation rows
    internal=balanced_accuracy_score(y_val, fit.predict(X_val))
    holdout=balanced_accuracy_score(y_hold, fit.predict(X_hold))
    metrics={
        "model_seed": MODEL_SEED,
        "n_train": len(train_ids),
        "n_internal": len(X_val),
        "n_holdout": len(X_hold),
        "selected_features": "|".join(fit.selector.get_feature_names_out()),
        "selector_repaired": fix_sel,
        "oversampling_repaired": fix_over,
        "edit_count": sum(edits),
        "legacy_edit_count": sum((fix_sel, fix_over,
                                  dup and drop_duplicates, scale and restrict_scaler)),
        "internal_balanced_accuracy": internal,
        "holdout_balanced_accuracy": holdout,
        "gap_pp": 100*(internal-holdout),
        "selector_internal_rows": int(fit.selector_fit_ids.isin(val_ids).sum()),
        "classifier_internal_copies": val_copies,
    }
    return metrics, fit


def source_trace(run, partitions, fitted, *, extended=False):
    labels=pd.concat([partitions[k][1] for k in ("train", "internal_val", "holdout_val")])
    origin=pd.concat([pd.Series(k, index=partitions[k][0].index)
                        for k in ("train", "internal_val", "holdout_val")])
    donors=fitted.copy_sources
    donor_ref=donors.astype("string")
    if len(donors):
        labels=pd.concat([labels, labels.loc[donors].set_axis(donors.index)])
        origin=pd.concat([origin, pd.Series("train", index=donors.index)])
    stages=[
        ("selector", fitted.selector_fit_ids, len(fitted.selector_fit_ids)),
        ("classifier", fitted.classifier_source_ids, len(fitted.train_ids)),
    ]
    if extended:
        if fitted.scaler is not None:
            stages.append(("scaler", fitted.scaler_fit_ids, len(fitted.scaler_fit_ids)))
        ids=fitted.duplicate_overlap_ids
        if len(ids):
            stages.append(("duplicates", ids, len(ids)))
    for stage, ids, n_orig in stages:
        pos=np.arange(len(ids))
        rows={
            **run,
            "stage": stage,
            "fit_position": pos,
            "source_row_id": ids,
            "source_partition": origin.loc[ids].to_numpy(),
            "source_label": labels.loc[ids].to_numpy(),
            "is_oversampled_copy": pos>=n_orig,
        }
        if extended:
            rows["donor_row_id"]=donor_ref.reindex(ids).array
        yield pd.DataFrame(rows)


def _make_evaluator(condition, partitions_by_seed, config):
    #configs without a mode use the signed pilot
    return CaseEvaluator(
        evaluate_case, condition=condition, partitions_by_seed=partitions_by_seed,
        gap_mode=config.get("gap_mode", "signed"),
        gap_improvement_tolerance_pp=config.get("gap_improvement_tolerance_pp", 0.0),
        gene_count=4 if config.get("extra_conditions") else 2,
    )


def _report_outcomes(config):
    enabled=config.get("report_repair_outcomes", False)
    if not isinstance(enabled, bool):
        raise ValueError("report_repair_outcomes must be true or false.")
    return enabled


def _candidate_rows(run, original, proposals, flags_by_seed, gap_tolerance_pp):
    #select a qualifying repair or retain the original
    chosen=select_best_candidate(proposals.values(), gap_tolerance_pp=gap_tolerance_pp)
    if original["structurally_clean"] and (chosen is None or not any(chosen["edits"])):
        chosen_status="original_clean"
    elif chosen is not None:
        chosen_status="accepted"
    else:
        chosen_status="original" if run["method"]=="original" else "no_qualifying_repair"
    if chosen is None:
        chosen=original

    #include the selected candidate even if not proposed
    candidates=dict(proposals)
    candidates.setdefault(chosen["edits"], chosen)
    inj_sel, inj_over, dup, scale=_case_bits(run["condition"])

    #report each candidate on every split
    for edits, cand in candidates.items():
        for seed, split in cand["per_seed"].items():
            flags=flags_by_seed[seed]
            baseline=split["original_metrics"]
            row={
                **run,
                "split_seed": seed,
                "split_file": f"splits/{split_filename(run['dataset'], seed)}",
                "restrict_selector": edits[0],
                "restrict_oversampling": edits[1],
                "proposed": edits in proposals,
                "distinct_candidates": len(proposals),
                "selected": edits==chosen["edits"],
                "selection_status": chosen_status,
                "candidate_status": cand["status"],
                "rejection_reasons": "|".join(cand["rejection_reasons"]),

                #pair the original flags with the injected leaks
                "selector_injected": inj_sel,
                "oversampling_injected": inj_over,
                "selector_flagged": "selector" in flags,
                "oversampling_flagged": "oversampling" in flags,

                #record the candidate trace checks and score changes
                "selector_training_only": split["selector_training_only"],
                "oversampling_training_only": split["oversampling_training_only"],
                "trace_clean_all_seeds": cand["trace_clean"],
                "original_internal_balanced_accuracy": baseline["internal_balanced_accuracy"],
                "original_holdout_balanced_accuracy": baseline["holdout_balanced_accuracy"],
                "original_gap_pp": baseline["gap_pp"],
                "gap_reduction_pp": split["gap_reduction_pp"],
                "holdout_change_pp": split["holdout_change_pp"],
                "mean_gap_reduction_pp": cand["mean_gap_reduction_pp"],
                "mean_holdout_change_pp": cand["mean_holdout_change_pp"],
                "candidate_runtime_s": split["candidate_runtime_s"],
                **split["candidate_metrics"],
                **{field: cand[field] for field in OUTCOME_FIELDS},
                "split_structurally_clean": split["structurally_clean"],
            }
            if len(edits)==4:
                row.update(
                    drop_duplicates=edits[2], restrict_scaler=edits[3],
                    duplicates_injected=dup, scaler_injected=scale,
                    duplicates_flagged="duplicates" in flags, scaler_flagged="scaler" in flags,
                    candidate_flags="|".join(sorted(split["flags"])),
                    **_trace_counts(split["candidate_fit"]),
                )
            yield row


def _trace_counts(fit):
    ids=fit.scaler_fit_ids
    return {"duplicate_overlap_count": len(fit.duplicate_overlap_ids),
            "scaler_fit_count": 0 if ids is None else len(ids)}


def _propose(search, evaluator, original, *, seed, budget, gap_tolerance_pp, options):
    #cache the candidates scored by this method
    proposals={}

    def score(edits):
        edits=repair_bits(edits, len(evaluator.zero))

        #score each proposal once and reuse the original
        if edits not in proposals:
            if len(proposals)==budget:
                raise ValueError(f"Search exceeded its budget of {budget} distinct candidates.")
            proposals[edits]=original if edits==evaluator.zero else evaluator.evaluate(edits)

        #send ranking fields to search and keep full results
        result=proposals[edits]
        return {key: result[key] for key in SEARCH_RESULT_FIELDS}

    #collect proposals through the scoring callback
    search(score, seed=seed, budget=budget, gap_tolerance_pp=gap_tolerance_pp, **options)
    return proposals


def _compare_case(dataset, condition, partitions_by_seed, config, search_methods):
    #share original fits across search methods
    ev=_make_evaluator(condition, partitions_by_seed, config)
    original=ev.evaluate(ev.zero)
    case={"dataset": dataset, "condition": condition}
    #legacy runs use the configured gap tie range
    gap_tol=config["gap_tolerance_pp"] if ev.legacy else 0.0

    #repair stages flagged on any split
    started=perf_counter()
    flags_by_seed={seed: ev.original_flags(seed) for seed in partitions_by_seed}
    flags=set().union(*flags_by_seed.values())
    edits=repair_edits(flags)[:2]
    if len(ev.zero)==4:
        edits=(*edits, "duplicates" in flags, "scaler" in flags)
    rule_proposals={edits: ev.evaluate(edits)} if any(edits) else {}
    rule_time=perf_counter()-started
    orig_time=sum(split["original_runtime_s"] for split in original["per_seed"].values())

    runs=[
        ({**case, "method": "original", "method_runtime_s": orig_time}, {}),
        ({**case, "method": "rule_based", "method_runtime_s": rule_time}, rule_proposals),
    ]

    size=2**len(ev.zero)
    for name, search in search_methods.items():
        exhaustive=name=="exhaustive"
        budget=size if exhaustive else config["candidate_budget"]
        seed=config["search_seed"]
        options=config.get("ga_options", {}) if name=="ga" else {}
        started=perf_counter()
        proposals=_propose(
            search, ev, original, seed=seed, budget=budget,
            gap_tolerance_pp=gap_tol, options=options,
        )
        if exhaustive and len(proposals)!=size:
            raise ValueError(f"Exhaustive search must evaluate all {size} repair combinations.")
        runs.append(({
            **case,
            "method": name,
            "search_seed": None if exhaustive else seed,
            "candidate_budget": budget,
            "method_runtime_s": perf_counter()-started,
        }, proposals))

    #use the same selection rule for all methods
    for run, proposals in runs:
        yield from _candidate_rows(run, original, proposals, flags_by_seed, gap_tol)


def _method_summary(rows):
    """Report clean candidates found even when selection falls back to the original."""
    keys=["dataset", "condition", "method"]
    if "search_seed" in rows:
        keys.append("search_seed")
    #use the original when a method has no proposals
    considered=rows["proposed"]|rows["distinct_candidates"].eq(0)
    outcomes=rows.assign(
        selected_structurally_clean=rows["selected"]&rows["structurally_clean"],
        structurally_clean=considered&rows["structurally_clean"],
    )
    return outcomes.groupby(keys, as_index=False, sort=False, dropna=False).agg(
        structurally_clean=("structurally_clean", "any"),
        accepted=("accepted", "any"),
        selected_structurally_clean=("selected_structurally_clean", "any"),
        selection_status=("selection_status", "first"),
        distinct_candidates=("distinct_candidates", "first"),
        gap_mode=("gap_mode", "first"),
        gap_improvement_tolerance_pp=("gap_improvement_tolerance_pp", "first"),
    )


def run_comparison(*, mode, config, datasets=None, search_methods=None, output_dir=None):
    """Write per-candidate and per-seed comparisons with each method's selection."""
    #choose datasets and seeds for this mode
    if mode not in ("pilot", "benchmark"):
        raise ValueError("Choose pilot or benchmark mode.")
    defaults=("wdbc",) if mode=="pilot" else tuple(DATASETS)
    datasets=tuple(dict.fromkeys(datasets)) if datasets else defaults
    seeds=(DEFAULT_SPLIT_SEED,) if mode=="pilot" else tuple(config["split_seeds"])
    if not seeds or any(type(seed) is not int or seed<0 for seed in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError("Split seeds must be distinct nonnegative integers.")

    #validate scoring and search options before fitting
    config={"gap_tolerance_pp": 0.0, "search_seed": 42, "candidate_budget": 4, **config}
    report=_report_outcomes(config)
    cases=_conditions(config)
    size=16 if config.get("extra_conditions") else 4
    tolerance=config["gap_tolerance_pp"]
    if not isfinite(tolerance) or tolerance<0:
        raise ValueError("Gap tie tolerance must be finite and nonnegative.")
    search_methods=search_methods or {}
    if search_methods and (
        type(config["candidate_budget"]) is not int or not 1<=config["candidate_budget"]<=size
    ):
        raise ValueError(f"The search candidate budget must be an integer from 1 to {size}.")

    #reuse the saved splits across conditions
    rows=[]
    for dataset in datasets:
        parts=load_partitions_by_seed(dataset, seeds)
        for condition in cases:
            rows.extend(_compare_case(dataset, condition, parts, config, search_methods))

    #name outputs by method and dataset subset
    filename="pilot" if mode=="pilot" else "benchmark_runs"
    if config.get("extra_conditions"):
        filename+="_extended"
    if not search_methods:
        filename+="_rules"
    if set(datasets)!=set(defaults):
        filename+="_"+"_".join(datasets)
    output_dir=RESULTS_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out=output_dir/f"{filename}.csv"

    #stage the csv before replacing the output file
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        staged=Path(temp_dir)/out.name
        results=pd.DataFrame(rows)
        if report:
            staged_summary=staged.with_name(staged.stem+"_summary.csv")
            _method_summary(results).to_csv(staged_summary, index=False)
        else:
            results=results.drop(columns=[*OUTCOME_FIELDS, "split_structurally_clean"])
        results.to_csv(staged, index=False)
        staged.replace(out)
        if report:
            staged_summary.replace(output_dir/staged_summary.name)
    return out


def main(*, output_dir=None, config=None):
    #collect scores and traces for originals and repairs
    config={} if config is None else config
    report=_report_outcomes(config)
    cases=_conditions(config)
    extended=bool(config.get("extra_conditions"))
    summaries=[]
    traces=[]
    for dataset in DATASETS:
        parts=load_partitions(dataset)
        for condition in cases:
            ev=_make_evaluator(condition, {DEFAULT_SPLIT_SEED: parts}, config)
            leaks=_case_bits(condition)[:len(ev.zero)]
            variants=[("original", ev.zero)]
            if any(leaks):
                variants.append(("manual_repair", leaks))

            for method, edits in variants:
                run={"dataset": dataset, "condition": condition, "method": method}
                cand=ev.evaluate(edits)
                split=cand["per_seed"][DEFAULT_SPLIT_SEED]
                summary={**run, "split_file": f"splits/{dataset}.csv", **split["candidate_metrics"]}
                if report:
                    summary.update({field: cand[field] for field in OUTCOME_FIELDS})
                if extended:
                    summary.update(zip(REPAIR_GENES, edits))
                    summary.update(_trace_counts(split["candidate_fit"]))
                summaries.append(summary)
                traces.extend(source_trace(run, parts, split["candidate_fit"], extended=extended))

    results=pd.DataFrame(summaries)
    output_dir=RESULTS_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix="_extended" if extended else ""
    summary_path=output_dir/f"baseline_and_manual_repairs{suffix}.csv"
    trace_path=output_dir/f"source_trace{suffix}.csv"

    #stage both reports before replacing the outputs
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        staged_summary=Path(temp_dir)/summary_path.name
        staged_trace=Path(temp_dir)/trace_path.name
        results.to_csv(staged_summary, index=False)
        pd.concat(traces, ignore_index=True).to_csv(staged_trace, index=False)
        staged_summary.replace(summary_path)
        staged_trace.replace(trace_path)

    #display validation scores and source counts
    display=results[[
        "dataset", "condition", "method", "internal_balanced_accuracy",
        "holdout_balanced_accuracy", "gap_pp", "selector_internal_rows",
        "classifier_internal_copies",
        *(["structurally_clean", "accepted"] if report else []),
    ]].rename(columns={
        "internal_balanced_accuracy": "internal",
        "holdout_balanced_accuracy": "holdout",
        "gap_pp": "gap (pp)",
    })
    print(display.to_string(index=False, formatters={
        "internal": "{:.2%}".format,
        "holdout": "{:.2%}".format,
        "gap (pp)": "{:+.2f}".format,
    }))
    print(f"\nSaved scores and row-source traces in {output_dir}")


def cli(argv=None):
    #parse options and default to the foundation run
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "pilot", "benchmark"), default="baseline")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--with-search", action="store_true", help="Include the three repair_search methods.")
    args=parser.parse_args(argv)
    config=json.loads(args.config.read_text(encoding="utf-8"))
    _conditions(config)
    if args.mode=="baseline":
        main(output_dir=args.output_dir, config=config)
        return

    #load search methods only when requested
    methods={}
    if args.with_search:
        try:
            import repair_search
        except ModuleNotFoundError as error:
            #propagate missing dependencies within search
            if error.name!="repair_search":
                raise
            parser.error("--with-search requires repair_search.py. See the README for its interface.")
        registry=getattr(repair_search, "SEARCH_METHODS", {})
        missing=[name for name in SEARCH_METHOD_NAMES if not callable(registry.get(name))]
        if missing:
            parser.error(f"repair_search.SEARCH_METHODS needs callables for {', '.join(missing)}.")
        space=getattr(repair_search, "SPACE", ())
        if config.get("extra_conditions") and space and all(len(bits)==2 for bits in space):
            parser.error("This repair_search module uses two genes. Four-gene search needs "
                         "the expanded partner module. Run without --with-search for rule-based repairs.")
        methods={name: registry[name] for name in SEARCH_METHOD_NAMES}

    #run the requested mode with the saved config
    out=run_comparison(
        mode=args.mode, config=config, datasets=args.datasets,
        search_methods=methods, output_dir=args.output_dir,
    )
    print(f"Saved candidate scores and selections to {out}")
    if _report_outcomes(config):
        print(f"Saved method outcomes to {out.with_name(out.stem+'_summary.csv')}")


if __name__=="__main__":
    cli()
