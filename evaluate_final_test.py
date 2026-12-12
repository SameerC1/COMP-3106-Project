#Evaluate the selected pipelines on the reserved final-test partition
#Rebuilds every pipeline that a method selected during the benchmark, fits it on the
#training rows only and scores it on the final-test rows. No repair search is repeated
#and final-test data is never used for selection
#Usage: python evaluate_final_test.py [--experiment-dir results/expanded_experiments]

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from dataset_loader import load_wdbc, load_spambase
from data_splits import (
    load_splits,
    get_partition,
    split_filename,
    SPLITS_DIR
)
from pipelines import fit_pipeline, MODEL_SEED
from checker import detect_leaks

ROOT = Path(__file__).resolve().parent

parser = ArgumentParser(description="Evaluate selected pipelines on the final-test partition.")
parser.add_argument(
    "--experiment-dir",
    default=str(ROOT / "results" / "expanded_experiments"),
    help="folder written by run_experiments.py and analyze_experiments.py"
)
OUTPUT = Path(parser.parse_args().experiment_dir) / "analysis"

LOADERS = {
    "wdbc": load_wdbc,
    "spambase": load_spambase
}

GENES = [
    "restrict_selector",
    "restrict_oversampling",
    "drop_duplicates",
    "restrict_scaler"
]

df = pd.read_csv(OUTPUT / "combined_candidates.csv")

selected = df[df["selected"] == True].copy()

keys = [
    "experiment_budget",
    "experiment_seed",
    "dataset",
    "condition",
    "method",
    "split_seed"
]

if selected.duplicated(keys).any():
    raise ValueError("Multiple selected candidates for the same case.")

partitions = {}
cache = {}
results = []

for dataset, loader in LOADERS.items():

    X, y, row_ids = loader()
    reference_test_ids = None

    for seed in [42, 43, 44, 45, 46]:

        assignments = load_splits(
            SPLITS_DIR / split_filename(dataset, seed),
            X, y, row_ids
        )

        parts = {
            name: get_partition(
                X, y, row_ids, assignments, name
            )
            for name in [
                "train",
                "internal_val",
                "holdout_val",
                "final_test"
            ]
        }

        test_ids = set(parts["final_test"][0].index)

        if reference_test_ids is None:
            reference_test_ids = test_ids
        elif test_ids != reference_test_ids:
            raise ValueError("Final-test membership changed.")

        for name in ["train", "internal_val", "holdout_val"]:
            if test_ids.intersection(parts[name][0].index):
                raise ValueError("Final-test partition overlap.")

        partitions[(dataset, seed)] = parts

for row in selected.itertuples(index=False):

    dataset = row.dataset
    seed = int(row.split_seed)

    edits = tuple(
        bool(getattr(row, gene))
        for gene in GENES
    )

    injected = (
        bool(row.selector_injected),
        bool(row.oversampling_injected),
        bool(row.duplicates_injected),
        bool(row.scaler_injected)
    )

    model_seed = int(row.model_seed)

    key = (dataset, seed, injected, edits, model_seed)

    if key not in cache:

        parts = partitions[(dataset, seed)]

        X_train, y_train = parts["train"]
        X_internal, y_internal = parts["internal_val"]
        X_holdout, y_holdout = parts["holdout_val"]
        X_test, y_test = parts["final_test"]

        fitted = fit_pipeline(
            X_train,
            y_train,
            X_internal,
            y_internal,
            X_holdout=X_holdout,
            feature_selection_leak=injected[0],
            oversampling_leak=injected[1],
            duplicate_leak=injected[2],
            scaler_leak=injected[3],
            edits=edits,
            random_state=model_seed
        )

        flags = detect_leaks(fitted, fitted.train_ids)

        internal_accuracy = balanced_accuracy_score(
            y_internal, fitted.predict(X_internal)
        )

        holdout_accuracy = balanced_accuracy_score(
            y_holdout, fitted.predict(X_holdout)
        )

        final_accuracy = balanced_accuracy_score(
            y_test, fitted.predict(X_test)
        )

        cache[key] = {
            "internal_balanced_accuracy": internal_accuracy,
            "holdout_balanced_accuracy": holdout_accuracy,
            "final_test_balanced_accuracy": final_accuracy,
            "structurally_clean": not flags,
            "remaining_flags": "|".join(sorted(flags)),
            "n_final_test": len(y_test)
        }

    scores = cache[key]

    if abs(
        scores["holdout_balanced_accuracy"]
        - row.holdout_balanced_accuracy
    ) > 1e-8:
        raise ValueError(
            f"Holdout reproduction mismatch: {key}"
        )

    results.append({
        "dataset": dataset,
        "condition": row.condition,
        "method": row.method,
        "experiment_budget": row.experiment_budget,
        "experiment_seed": row.experiment_seed,
        "split_seed": seed,
        "selection_status": row.selection_status,
        "accepted": row.accepted,
        "edit_count": row.edit_count,
        **dict(zip(GENES, edits)),
        **scores
    })

results = pd.DataFrame(results)

baseline = results[
    results["method"] == "original"
][[
    "dataset",
    "condition",
    "split_seed",
    "experiment_budget",
    "experiment_seed",
    "final_test_balanced_accuracy"
]].rename(columns={
    "final_test_balanced_accuracy": "original_final_accuracy"
})

results = results.merge(
    baseline,
    on=[
        "dataset",
        "condition",
        "split_seed",
        "experiment_budget",
        "experiment_seed"
    ],
    how="left",
    validate="many_to_one"
)

if results["original_final_accuracy"].isna().any():
    raise ValueError("Missing original baseline.")

results["final_test_change_pp"] = 100 * (
    results["final_test_balanced_accuracy"]
    - results["original_final_accuracy"]
)

results.to_csv(
    OUTPUT / "final_test_results.csv",
    index=False
)

leaky = results[results["condition"] != "clean"]

summary = (
    leaky.groupby(["experiment_budget", "method"])
    .agg(
        mean_holdout_accuracy=(
            "holdout_balanced_accuracy", "mean"
        ),
        mean_final_test_accuracy=(
            "final_test_balanced_accuracy", "mean"
        ),
        mean_final_test_change_pp=(
            "final_test_change_pp", "mean"
        )
    )
    .reset_index()
)

summary.to_csv(
    OUTPUT / "final_test_summary.csv",
    index=False
)

print("Selected pipeline evaluations:", len(results))
print("Unique reconstructed pipelines:", len(cache))

print("\nFINAL TEST RESULTS")
print(summary.round(4).to_string(index=False))

print(f"\nResults saved to {OUTPUT}")
