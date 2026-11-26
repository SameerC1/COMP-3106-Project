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
from evaluation import NO_EDITS, CaseEvaluator, select_best_candidate
from pipelines import MODEL_SEED, fit_pipeline
from repair_rules import detect_leaks, repair_edits


DATASETS={"wdbc": load_wdbc, "spambase": load_spambase}
#each tuple lists the feature-selection leak first and the oversampling leak second
CASES={
    "clean": (False, False),
    "feature_selection_leak": (True, False),
    "oversampling_leak": (False, True),
    "combined_leak": (True, True),
}
#save results beside this script regardless of where the command is run
RESULTS_DIR=Path(__file__).resolve().parent / "results"
CONFIG_PATH=RESULTS_DIR.parent / "configs" / "benchmark.json"
SEARCH_METHOD_NAMES=("exhaustive", "random_search", "ga")
SEARCH_RESULT_FIELDS=(
    "edits", "accepted", "status", "trace_clean", "structurally_clean", "edit_count",
    "mean_gap_reduction_pp", "mean_holdout_change_pp",
)
OUTCOME_FIELDS=("structurally_clean", "accepted", "gap_mode", "gap_improvement_tolerance_pp")


def load_partitions(dataset):
    #Return the original seed's development partitions for the foundation run
    #Reuse the same split loader for the foundation and multi-seed runs
    return load_partitions_by_seed(dataset, (DEFAULT_SPLIT_SEED,))[DEFAULT_SPLIT_SEED]


def load_partitions_by_seed(dataset, seeds):
    #Load saved splits and check that they share one reserved final test fold#
    #Load the dataset once so all saved assignments use the same row IDs
    X, y, row_ids=DATASETS[dataset]()
    partitions_by_seed={}
    final_test_ids=None
    for seed in seeds:
        path=SPLITS_DIR / split_filename(dataset, seed)
        assignments=load_splits(path, X, y, row_ids)

        #Use the first split to check that each seed reserves the same final-test rows
        test_ids=set(assignments.loc[assignments["partition"].eq("final_test"), "row_id"])
        if final_test_ids is not None and test_ids!=final_test_ids:
            raise ValueError(f"Final-test membership differs in {path}.")
        final_test_ids=test_ids

        #Give the evaluator only the partitions used during development.
        partitions_by_seed[seed]={
            name: get_partition(X, y, row_ids, assignments, name)
            for name in ("train", "internal_val", "holdout_val")
        }
    return partitions_by_seed


def evaluate_case(partitions, condition, *, restrict_selector=False, restrict_oversampling=False):
    #Fit one condition and score it on the unchanged validation rows
    X_train, y_train=partitions["train"]
    X_internal, y_internal=partitions["internal_val"]
    X_holdout, y_holdout=partitions["holdout_val"]
    #count a repair only when it switches off a leak present in this condition
    injected_selector,injected_oversampling=CASES[condition]
    selector_repaired=injected_selector and restrict_selector
    oversampling_repaired=injected_oversampling and restrict_oversampling
    selector_leaks=injected_selector and not selector_repaired
    oversampling_leaks=injected_oversampling and not oversampling_repaired
    #refit from scratch. Training and internal validation are the only possible fit sources
    fitted=fit_pipeline(X_train,y_train,X_internal,y_internal,feature_selection_leak=selector_leaks,oversampling_leak=oversampling_leaks)
    #check selector's actual fit IDs against the rows this case should use
    train_ids=X_train.index
    internal_ids=X_internal.index
    development_ids=train_ids.append(internal_ids)
    selector_expected=development_ids if selector_leaks else train_ids
    if not fitted.selector_fit_ids.equals(selector_expected):
        raise RuntimeError("Selector fit rows do not match the condition's allowed sources.")

    #oversampling appends copies after the original training rows
    classifier_ids=fitted.classifier_source_ids
    classifier_expected=development_ids if oversampling_leaks else train_ids
    if not classifier_ids[:len(train_ids)].equals(train_ids):
        raise RuntimeError("Oversampling must preserve the original training rows and order.")
    if not classifier_ids.isin(classifier_expected).all():
        raise RuntimeError("A classifier training row came from an unexpected partition.")
    #leaky sampler needs at least one validation copy. A clean sampler needs zero
    internal_copies=int(classifier_ids.isin(internal_ids).sum())
    if bool(internal_copies)!=oversampling_leaks:
        raise RuntimeError("Oversampling copied unexpected validation sources.")
    #balanced accuracy averages recall across classes. Use the same scoring rows for each variant
    internal=balanced_accuracy_score(y_internal, fitted.predict(X_internal))
    holdout=balanced_accuracy_score(y_holdout, fitted.predict(X_holdout))
    return {
        "model_seed": MODEL_SEED,
        "n_train": len(X_train),
        "n_internal": len(X_internal),
        "n_holdout": len(X_holdout),
        "selected_features": "|".join(fitted.selector.get_feature_names_out()),
        "selector_repaired": selector_repaired,
        "oversampling_repaired": oversampling_repaired,
        "edit_count": int(selector_repaired) + int(oversampling_repaired),
        "internal_balanced_accuracy": internal,
        "holdout_balanced_accuracy": holdout,
        "gap_pp": 100 * (internal - holdout),
        "selector_internal_rows": int(fitted.selector_fit_ids.isin(internal_ids).sum()),
        "classifier_internal_copies": internal_copies,
    }, fitted


def source_trace(run, partitions, fitted):
    #create one trace row per observation used at either fit step
    _, y_train=partitions["train"]
    _, y_internal=partitions["internal_val"]
    labels=pd.concat([y_train, y_internal])
    stages=(
        ("selector", fitted.selector_fit_ids, len(fitted.selector_fit_ids)),
        ("classifier", fitted.classifier_source_ids, len(y_train)),
    )
    for stage, ids, original_count in stages:
        positions=np.arange(len(ids))
        yield pd.DataFrame({
            **run,
            "stage": stage,
            "fit_position": positions,
            "source_row_id": ids,
            "source_partition": np.where(ids.isin(y_train.index), "train", "internal_val"),
            "source_label": labels.loc[ids].to_numpy(),
            "is_oversampled_copy": positions >= original_count,
        })


def _configured_evaluator(condition, partitions_by_seed, config):
    return CaseEvaluator(
        evaluate_case, condition=condition, partitions_by_seed=partitions_by_seed,
        gap_mode=config.get("gap_mode", "signed"),
        gap_improvement_tolerance_pp=config.get("gap_improvement_tolerance_pp", 0.0),
    )


def _report_repair_outcomes(config):
    enabled = config.get("report_repair_outcomes", False)
    if not isinstance(enabled, bool):
        raise ValueError("report_repair_outcomes must be true or false.")
    return enabled


def _candidate_rows(run, original, proposals, flags_by_seed, gap_tolerance_pp):
    #pick the best qualifying candidate or keep the original pipeline
    chosen=select_best_candidate(proposals.values(), gap_tolerance_pp=gap_tolerance_pp)
    if chosen is not None:
        selection_status="accepted"
    elif original["status"]=="original_clean":
        selection_status="original_clean"
    else:
        selection_status="original" if run["method"]=="original" else "no_qualifying_repair"
    if chosen is None:
        chosen=original

    #Include the selected configuration in the CSV even if it was never proposed
    candidates=dict(proposals)
    candidates.setdefault(chosen["edits"], chosen)
    selector_injected, oversampling_injected=CASES[run["condition"]]

    #Write a row for each candidate on each split so readers can check paired scores
    for edits, candidate in candidates.items():
        for seed, split in candidate["per_seed"].items():
            flags=flags_by_seed[seed]
            baseline=split["original_metrics"]
            yield {
                **run,
                "split_seed": seed,
                "split_file": f"splits/{split_filename(run['dataset'], seed)}",
                "restrict_selector": edits[0],
                "restrict_oversampling": edits[1],
                "proposed": edits in proposals,
                "distinct_candidates": len(proposals),
                "selected": edits==chosen["edits"],
                "selection_status": selection_status,
                "candidate_status": candidate["status"],
                "rejection_reasons": "|".join(candidate["rejection_reasons"]),

                #Keep the original's detected flags beside the injected leak labels.
                "selector_injected": selector_injected,
                "oversampling_injected": oversampling_injected,
                "selector_flagged": "selector" in flags,
                "oversampling_flagged": "oversampling" in flags,

                #Record the candidate's own trace checks and paired score changes.
                "selector_training_only": split["selector_training_only"],
                "oversampling_training_only": split["oversampling_training_only"],
                "trace_clean_all_seeds": candidate["trace_clean"],
                "original_internal_balanced_accuracy": baseline["internal_balanced_accuracy"],
                "original_holdout_balanced_accuracy": baseline["holdout_balanced_accuracy"],
                "original_gap_pp": baseline["gap_pp"],
                "gap_reduction_pp": split["gap_reduction_pp"],
                "holdout_change_pp": split["holdout_change_pp"],
                "mean_gap_reduction_pp": candidate["mean_gap_reduction_pp"],
                "mean_holdout_change_pp": candidate["mean_holdout_change_pp"],
                "candidate_runtime_s": split["candidate_runtime_s"],
                **split["candidate_metrics"],
                **{field: candidate[field] for field in OUTCOME_FIELDS},
                "split_structurally_clean": split["structurally_clean"],
            }


def _search_proposals(search, evaluator, original, *, seed, budget, gap_tolerance_pp, options):
    #Keep a cache of the edit pairs scored by this search method.
    proposals={}

    def score(edits):
        #Normalize 0/1 and Boolean flags to the same keys for the cache.
        edits=tuple(edits)
        if len(edits)!=2 or any(flag not in (False, True) for flag in edits):
            raise ValueError("Search candidates must contain two binary edit flags.")
        edits=tuple(map(bool, edits))

        #Count each distinct proposal once and reuse the original score for no edits.
        if edits not in proposals:
            if len(proposals)==budget:
                raise ValueError(f"Search exceeded its budget of {budget} distinct candidates.")
            proposals[edits]=original if edits==NO_EDITS else evaluator.evaluate(edits)

        #Return the ranking fields to the search and keep detailed results for the CSV.
        result=proposals[edits]
        return {key: result[key] for key in SEARCH_RESULT_FIELDS}

    #Run the search through the callback to collect every proposal it scores.
    search(score, seed=seed, budget=budget, gap_tolerance_pp=gap_tolerance_pp, **options)
    return proposals


def _compare_case(dataset, condition, partitions_by_seed, config, search_methods):
    #Share an evaluator and the same original fits across all methods for this case.
    evaluator = _configured_evaluator(condition, partitions_by_seed, config)
    original=evaluator.evaluate(NO_EDITS)
    case={"dataset": dataset, "condition": condition}
    gap_tolerance=config["gap_tolerance_pp"]

    #Propose one rule-based repair covering every stage flagged on any split.
    started=perf_counter()
    flags_by_seed={
        seed: detect_leaks(evaluator.original_fit(seed), partitions["train"][0].index)
        for seed, partitions in partitions_by_seed.items()
    }
    edits=repair_edits(set().union(*flags_by_seed.values()))
    rule_proposals={edits: evaluator.evaluate(edits)} if edits!=NO_EDITS else {}
    rule_runtime=perf_counter() - started
    original_runtime=sum(split["original_runtime_s"] for split in original["per_seed"].values())

    comparisons=[
        ({**case, "method": "original", "method_runtime_s": original_runtime}, {}),
        ({**case, "method": "rule_based", "method_runtime_s": rule_runtime}, rule_proposals),
    ]

    #Exhaustive search scores all four edit pairs. GA and random search share a budget.
    for name, search in search_methods.items():
        exhaustive=name=="exhaustive"
        budget=4 if exhaustive else config["candidate_budget"]
        seed=config["search_seed"]
        options=config.get("ga_options", {}) if name=="ga" else {}
        started=perf_counter()
        proposals=_search_proposals(
            search, evaluator, original, seed=seed, budget=budget,
            gap_tolerance_pp=gap_tolerance, options=options,
        )
        if exhaustive and len(proposals)!=4:
            raise ValueError("Exhaustive search must evaluate all four edit combinations.")
        comparisons.append(({
            **case,
            "method": name,
            "search_seed": None if exhaustive else seed,
            "candidate_budget": budget,
            "method_runtime_s": perf_counter() - started,
        }, proposals))

    #Use the same selection rule and output columns for every method.
    for run, proposals in comparisons:
        yield from _candidate_rows(run, original, proposals, flags_by_seed, gap_tolerance)


def _method_summary(rows):
    """Report clean candidates found even when selection falls back to the original."""
    keys = ["dataset", "condition", "method"]
    if "search_seed" in rows:
        keys.append("search_seed")
    # Methods without proposals evaluate only the original pipeline.
    considered = rows["proposed"] | rows["distinct_candidates"].eq(0)
    outcomes = rows.assign(
        selected_structurally_clean=rows["selected"] & rows["structurally_clean"],
        structurally_clean=considered & rows["structurally_clean"],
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
    #Pick datasets and split seeds for the selected mode.
    if mode not in ("pilot", "benchmark"):
        raise ValueError("Choose pilot or benchmark mode.")
    default_datasets=("wdbc",) if mode=="pilot" else tuple(DATASETS)
    datasets=tuple(dict.fromkeys(datasets)) if datasets else default_datasets
    seeds=(DEFAULT_SPLIT_SEED,) if mode=="pilot" else tuple(config["split_seeds"])
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError("Split seeds must be distinct nonnegative integers.")

    #Validate the selection tolerance and optional search budget before fitting.
    config={"gap_tolerance_pp": 0.0, "search_seed": 42, "candidate_budget": 4, **config}
    report_outcomes = _report_repair_outcomes(config)
    tolerance=config["gap_tolerance_pp"]
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Gap tie tolerance must be finite and nonnegative.")
    search_methods=search_methods or {}
    if search_methods and (
        type(config["candidate_budget"]) is not int or not 1 <= config["candidate_budget"] <= 4
    ):
        raise ValueError("The search candidate budget must be an integer from 1 to 4.")

    #Reuse each dataset's saved splits across its four leakage conditions.
    rows=[]
    for dataset in datasets:
        partitions_by_seed=load_partitions_by_seed(dataset, seeds)
        for condition in CASES:
            rows.extend(_compare_case(dataset, condition, partitions_by_seed, config, search_methods))

    #Use distinct filenames for rule-only runs and dataset subsets.
    filename="pilot" if mode=="pilot" else "benchmark_runs"
    if not search_methods:
        filename += "_rules"
    if set(datasets)!=set(default_datasets):
        filename += "_" + "_".join(datasets)
    output_dir=RESULTS_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path=output_dir / f"{filename}.csv"

    #Finish writing the CSV before replacing the file at its final path.
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        staged=Path(temp_dir) / output_path.name
        results = pd.DataFrame(rows)
        if report_outcomes:
            staged_summary = staged.with_name(staged.stem + "_summary.csv")
            _method_summary(results).to_csv(staged_summary, index=False)
        else:
            results = results.drop(columns=[*OUTCOME_FIELDS, "split_structurally_clean"])
        results.to_csv(staged, index=False)
        staged.replace(output_path)
        if report_outcomes:
            staged_summary.replace(output_dir / staged_summary.name)
    return output_path


def main(*, output_dir=None, config=None):
    #Collect score and trace rows for the original pipelines and manual repairs.
    config = {} if config is None else config
    report_outcomes = _report_repair_outcomes(config)
    summaries=[]
    traces=[]
    for dataset in DATASETS:
        partitions=load_partitions(dataset)
        for condition, leaks in CASES.items():
            evaluator = _configured_evaluator(condition, {DEFAULT_SPLIT_SEED: partitions}, config)
            variants=[("original", False, False)]
            if any(leaks):
                variants.append(("manual_repair", *leaks))

            for method, restrict_selector, restrict_oversampling in variants:
                run={"dataset": dataset, "condition": condition, "method": method}
                candidate = evaluator.evaluate((restrict_selector, restrict_oversampling))
                split = candidate["per_seed"][DEFAULT_SPLIT_SEED]
                summary = {**run, "split_file": f"splits/{dataset}.csv", **split["candidate_metrics"]}
                if report_outcomes:
                    summary.update({field: candidate[field] for field in OUTCOME_FIELDS})
                summaries.append(summary)
                traces.extend(source_trace(run, partitions, split["candidate_fit"]))

    results=pd.DataFrame(summaries)
    output_dir=RESULTS_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path=output_dir / "baseline_and_manual_repairs.csv"
    trace_path=output_dir / "source_trace.csv"

    #Write both reports in a temporary directory before moving them into place.
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        staged_summary=Path(temp_dir) / summary_path.name
        staged_trace=Path(temp_dir) / trace_path.name
        results.to_csv(staged_summary, index=False)
        pd.concat(traces, ignore_index=True).to_csv(staged_trace, index=False)
        staged_summary.replace(summary_path)
        staged_trace.replace(trace_path)

    #Print a compact view of the scores and the number of validation sources used.
    display=results[[
        "dataset", "condition", "method", "internal_balanced_accuracy",
        "holdout_balanced_accuracy", "gap_pp", "selector_internal_rows",
        "classifier_internal_copies",
        *(["structurally_clean", "accepted"] if report_outcomes else []),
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
    #Parse the options and send the default command to the foundation benchmark.
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "pilot", "benchmark"), default="baseline")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--with-search", action="store_true", help="Include the three repair_search methods.")
    args=parser.parse_args(argv)
    config=json.loads(args.config.read_text(encoding="utf-8"))
    if args.mode=="baseline":
        main(output_dir=args.output_dir, config=config)
        return

    #load optional search methods only when the caller requests them
    search_methods={}
    if args.with_search:
        try:
            import repair_search
        except ModuleNotFoundError as error:
            #Report missing dependencies inside the module through their original error.
            if error.name!="repair_search":
                raise
            parser.error("--with-search requires repair_search.py. See the README for its interface.")
        registry=getattr(repair_search, "SEARCH_METHODS", {})
        missing=[name for name in SEARCH_METHOD_NAMES if not callable(registry.get(name))]
        if missing:
            parser.error(f"repair_search.SEARCH_METHODS needs callables for {', '.join(missing)}.")
        search_methods={name: registry[name] for name in SEARCH_METHOD_NAMES}

    #run the pilot or benchmark using the settings from the config file
    output_path=run_comparison(
        mode=args.mode, config=config, datasets=args.datasets,
        search_methods=search_methods, output_dir=args.output_dir,
    )
    print(f"Saved candidate scores and selections to {output_path}")
    if _report_repair_outcomes(config):
        print(f"Saved method outcomes to {output_path.with_name(output_path.stem + '_summary.csv')}")


if __name__=="__main__":
    cli()
