#Score the leakage checker against the injected leak labels
#Uses the original (unrepaired) pipeline of every dataset, condition and split, and
#writes per-leak precision, recall and F1 to <experiment-dir>/analysis/detection_metrics.csv
#Usage: python evaluate_detection.py [--experiment-dir results/expanded_experiments]

from argparse import ArgumentParser
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent

parser = ArgumentParser(description="Compute leakage detection metrics.")
parser.add_argument(
    "--experiment-dir",
    default=str(ROOT / "results" / "expanded_experiments"),
    help="folder written by run_experiments.py and analyze_experiments.py"
)
OUTPUT = Path(parser.parse_args().experiment_dir) / "analysis"

df = pd.read_csv(OUTPUT / "combined_candidates.csv")

original = df[
    (df["method"] == "original") &
    (df["experiment_budget"] == 16) &
    (df["experiment_seed"] == 42)
].copy()

original = original.drop_duplicates(
    subset=["dataset", "condition", "split_seed"]
)

leakage_types = [
    "selector",
    "oversampling",
    "duplicates",
    "scaler"
]

results = []
all_actual = []
all_predicted = []

for leakage in leakage_types:

    actual = original[f"{leakage}_injected"].astype(int)
    predicted = original[f"{leakage}_flagged"].astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    results.append({
        "leakage_type": leakage,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1_score": f1_score(
            actual, predicted, zero_division=0
        )
    })

    all_actual.extend(actual.tolist())
    all_predicted.extend(predicted.tolist())

tn, fp, fn, tp = confusion_matrix(
    all_actual, all_predicted, labels=[0, 1]
).ravel()

results.append({
    "leakage_type": "overall_micro",
    "true_positives": tp,
    "false_positives": fp,
    "true_negatives": tn,
    "false_negatives": fn,
    "precision": precision_score(
        all_actual, all_predicted, zero_division=0
    ),
    "recall": recall_score(
        all_actual, all_predicted, zero_division=0
    ),
    "f1_score": f1_score(
        all_actual, all_predicted, zero_division=0
    )
})

results = pd.DataFrame(results)

results.to_csv(
    OUTPUT / "detection_metrics.csv",
    index=False
)

print("Original pipeline cases:", len(original))
print("Total leakage checks:", len(all_actual))

print("\nLEAKAGE DETECTION RESULTS")
print(results.round(4).to_string(index=False))
