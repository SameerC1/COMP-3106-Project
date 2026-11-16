"""Run the four foundation benchmark conditions and their manual repairs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from data_splits import SPLITS_DIR, get_partition, load_splits
from dataset_loader import load_spambase, load_wdbc
from pipelines import MODEL_SEED, fit_pipeline


DATASETS={"wdbc": load_wdbc, "spambase": load_spambase}
#each tuple lists the feature-selection leak first and the oversampling leak second
CASES={
    "clean": (False, False),
    "feature_selection_leak": (True, False),
    "oversampling_leak": (False, True),
    "combined_leak": (True, True),
}
#save results beside this script regardless of where the command is run
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_partitions(dataset):
    """Load and validate the saved assignments, then get the development rows."""
    X,y,row_ids=DATASETS[dataset]()
    assignments=load_splits(SPLITS_DIR / f"{dataset}.csv", X, y, row_ids)
    #reuse these across every case and repair for this dataset
    return {
        name: get_partition(X, y, row_ids, assignments, name)
        for name in ("train", "internal_val", "holdout_val")
    }


def evaluate_case(partitions, condition, *, restrict_selector=False, restrict_oversampling=False):
    """Fit one condition and score it on the unchanged validation rows."""
    X_train, y_train=partitions["train"]
    X_internal, y_internal=partitions["internal_val"]
    X_holdout, y_holdout=partitions["holdout_val"]
    #count a repair only when it switches off a leak present in this condition
    injected_selector,injected_oversampling = CASES[condition]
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
    """Create one trace row per observation used at either fit step."""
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


def main():
    summaries=[]
    traces=[]
    for dataset in DATASETS:
        partitions = load_partitions(dataset)
        for condition, leaks in CASES.items():
            variants = [("original", False, False)]
            if any(leaks):
                variants.append(("manual_repair", *leaks))

            for method, restrict_selector, restrict_oversampling in variants:
                run = {"dataset": dataset, "condition": condition, "method": method}
                metrics, fitted = evaluate_case(
                    partitions,
                    condition,
                    restrict_selector=restrict_selector,
                    restrict_oversampling=restrict_oversampling,
                )
                summaries.append({**run, "split_file": f"splits/{dataset}.csv", **metrics})
                traces.extend(source_trace(run, partitions, fitted))

    results=pd.DataFrame(summaries)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary_path=RESULTS_DIR / "baseline_and_manual_repairs.csv"
    trace_path=RESULTS_DIR / "source_trace.csv"
    with TemporaryDirectory(dir=RESULTS_DIR) as temp_dir:
        staged_summary=Path(temp_dir) / summary_path.name
        staged_trace=Path(temp_dir) / trace_path.name
        results.to_csv(staged_summary, index=False)
        pd.concat(traces, ignore_index=True).to_csv(staged_trace, index=False)
        staged_summary.replace(summary_path)
        staged_trace.replace(trace_path)

    display=results[[
        "dataset", "condition", "method", "internal_balanced_accuracy",
        "holdout_balanced_accuracy", "gap_pp", "selector_internal_rows",
        "classifier_internal_copies",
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
    print(f"\nSaved scores and row-source traces in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
