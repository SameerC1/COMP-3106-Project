
#Combine the outputs of every budget/seed run into analysis tables
#Reads <experiment-dir>/budget_*_seed_*/ and writes CSV summaries to <experiment-dir>/analysis/
#Usage: python analyze_experiments.py [--experiment-dir results/expanded_experiments]

from argparse import ArgumentParser
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

parser = ArgumentParser(description="Combine benchmark runs into analysis tables.")
parser.add_argument(
    "--experiment-dir",
    default=str(ROOT / "results" / "expanded_experiments"),
    help="folder written by run_experiments.py"
)
RESULTS = Path(parser.parse_args().experiment_dir)
OUTPUT = RESULTS / "analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

summaries = []
candidates = []

for folder in sorted(RESULTS.glob("budget_*_seed_*")):

    parts = folder.name.split("_")
    budget = int(parts[1])
    seed = int(parts[3])

    summary = pd.read_csv(
        folder / "benchmark_runs_extended_summary.csv"
    )

    detail = pd.read_csv(
        folder / "benchmark_runs_extended.csv"
    )

    for df in (summary, detail):
        df["experiment_budget"] = budget
        df["experiment_seed"] = seed

    summaries.append(summary)
    candidates.append(detail)

summary = pd.concat(summaries, ignore_index=True)
detail = pd.concat(candidates, ignore_index=True)

summary.to_csv(
    OUTPUT / "combined_summary.csv", index=False
)

detail.to_csv(
    OUTPUT / "combined_candidates.csv", index=False
)

leaky = summary[summary["condition"] != "clean"].copy()

success = (
    leaky.groupby(["experiment_budget", "method"])
    .agg(
        total_cases=("accepted", "size"),
        structural_successes=("structurally_clean", "sum"),
        accepted_repairs=("accepted", "sum"),
        selected_clean=("selected_structurally_clean", "sum"),
        mean_candidates=("distinct_candidates", "mean")
    )
    .reset_index()
)

success["structural_success_pct"] = (
    100 * success["structural_successes"]
    / success["total_cases"]
)

success["accepted_success_pct"] = (
    100 * success["accepted_repairs"]
    / success["total_cases"]
)

success.to_csv(
    OUTPUT / "repair_success.csv", index=False
)

selected = detail[
    (detail["selected"] == True)
    & (detail["condition"] != "clean")
].copy()

metrics = (
    selected.groupby(["experiment_budget", "method"])
    .agg(
        mean_internal_accuracy=(
            "internal_balanced_accuracy", "mean"
        ),
        mean_holdout_accuracy=(
            "holdout_balanced_accuracy", "mean"
        ),
        mean_gap_reduction_pp=(
            "gap_reduction_pp", "mean"
        ),
        mean_holdout_change_pp=(
            "holdout_change_pp", "mean"
        ),
        mean_edits=("edit_count", "mean")
    )
    .reset_index()
)

metrics.to_csv(
    OUTPUT / "performance_metrics.csv", index=False
)

runtime = detail.drop_duplicates(
    subset=[
        "experiment_budget",
        "experiment_seed",
        "dataset",
        "condition",
        "method"
    ]
)

runtime = runtime[runtime["condition"] != "clean"]

runtime_summary = (
    runtime.groupby(["experiment_budget", "method"])
    .agg(
        mean_runtime_s=("method_runtime_s", "mean"),
        std_runtime_s=("method_runtime_s", "std")
    )
    .reset_index()
)

runtime_summary.to_csv(
    OUTPUT / "runtime_metrics.csv", index=False
)

seed_results = (
    leaky.groupby([
        "experiment_budget",
        "method",
        "experiment_seed"
    ])["accepted"]
    .mean()
    .mul(100)
    .reset_index(name="success_pct")
)

variation = (
    seed_results.groupby(["experiment_budget", "method"])
    .agg(
        mean_success_pct=("success_pct", "mean"),
        std_success_pct=("success_pct", "std"),
        min_success_pct=("success_pct", "min"),
        max_success_pct=("success_pct", "max")
    )
    .reset_index()
)

variation.to_csv(
    OUTPUT / "seed_variation.csv", index=False
)

print("\nREPAIR SUCCESS")
print(success.round(3).to_string(index=False))

print("\nPERFORMANCE METRICS")
print(metrics.round(4).to_string(index=False))

print("\nRUNTIME METRICS")
print(runtime_summary.round(4).to_string(index=False))

print("\nVARIATION ACROSS SEARCH SEEDS")
print(variation.round(3).to_string(index=False))

print(f"\nAnalysis saved to {OUTPUT}")
