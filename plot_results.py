#Plot the analysis tables as figures in <experiment-dir>/analysis/figures/
#Usage: python plot_results.py [--experiment-dir results/expanded_experiments]

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

parser = ArgumentParser(description="Plot benchmark analysis figures.")
parser.add_argument(
    "--experiment-dir",
    default=str(ROOT / "results" / "expanded_experiments"),
    help="folder written by run_experiments.py and analyze_experiments.py"
)
ANALYSIS = Path(parser.parse_args().experiment_dir) / "analysis"
OUTPUT = ANALYSIS / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "ga",
    "random_search",
    "exhaustive",
    "rule_based"
]

LABELS = {
    "ga": "Genetic Algorithm",
    "random_search": "Random Search",
    "exhaustive": "Exhaustive Search",
    "rule_based": "Rule-Based Repair",
    "original": "Original Pipeline"
}


def plot_metric(filename, metric, ylabel, title,
                output_name, methods=METHODS,
                multiplier=1):

    df = pd.read_csv(ANALYSIS / filename)

    plt.figure(figsize=(9, 5))

    for method in methods:
        rows = df[df["method"] == method]
        rows = rows.sort_values("experiment_budget")

        plt.plot(
            rows["experiment_budget"],
            rows[metric] * multiplier,
            marker="o",
            label=LABELS[method]
        )

    plt.xlabel("Candidate Budget")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks([4, 8, 12, 16])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / output_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


plot_metric(
    "repair_success.csv",
    "accepted_success_pct",
    "Accepted Repair Success (%)",
    "Accepted Repair Success by Candidate Budget",
    "01_accepted_repair_success.png"
)

plot_metric(
    "repair_success.csv",
    "structural_success_pct",
    "Structural Success (%)",
    "Structural Repair Success by Candidate Budget",
    "02_structural_success.png"
)

plot_metric(
    "runtime_metrics.csv",
    "mean_runtime_s",
    "Mean Runtime (seconds)",
    "Runtime Comparison of Repair Methods",
    "03_runtime_comparison.png"
)

plot_metric(
    "performance_metrics.csv",
    "mean_holdout_accuracy",
    "Balanced Accuracy (%)",
    "Holdout Balanced Accuracy",
    "04_holdout_accuracy.png",
    methods=["original", *METHODS],
    multiplier=100
)

plot_metric(
    "performance_metrics.csv",
    "mean_gap_reduction_pp",
    "Mean Gap Reduction (percentage points)",
    "Absolute Performance Gap Reduction",
    "05_gap_reduction.png"
)

plot_metric(
    "performance_metrics.csv",
    "mean_edits",
    "Mean Number of Edits",
    "Repair Edit Count Comparison",
    "06_repair_edits.png"
)

plot_metric(
    "final_test_summary.csv",
    "mean_final_test_accuracy",
    "Balanced Accuracy (%)",
    "Independent Final-Test Balanced Accuracy",
    "07_final_test_accuracy.png",
    methods=["original", *METHODS],
    multiplier=100
)

plot_metric(
    "final_test_summary.csv",
    "mean_final_test_change_pp",
    "Accuracy Change (percentage points)",
    "Independent Final-Test Accuracy Change",
    "08_final_test_change.png"
)

plot_metric(
    "seed_variation.csv",
    "std_success_pct",
    "Standard Deviation (percentage points)",
    "Repair Success Variation Across Search Seeds",
    "09_seed_variation.png",
    methods=["ga", "random_search"]
)

print(f"All nine figures saved to {OUTPUT}")
