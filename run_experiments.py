
#Run the full benchmark: every candidate budget with every search seed
#Each run calls benchmark_runner.py on both datasets and all five development splits
#Usage: python run_experiments.py [--config configs/benchmark.json] [--output-dir results/expanded_experiments]
#GA sensitivity run: python run_experiments.py --config configs/benchmark_ga_pop4.json --output-dir results/ga_population4_experiments

import json
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

parser = ArgumentParser(description="Run all budget and search-seed combinations.")
parser.add_argument(
    "--config",
    default=str(ROOT / "configs" / "benchmark.json"),
    help="base benchmark config; its ga_options are kept for every run"
)
parser.add_argument(
    "--output-dir",
    default=str(ROOT / "results" / "expanded_experiments"),
    help="folder for the per-run results"
)
args = parser.parse_args()

BASE_CONFIG = Path(args.config)
EXPERIMENT_DIR = Path(args.output_dir)
CONFIG_DIR = EXPERIMENT_DIR / "configs"

BUDGETS = [4, 8, 12, 16]
SEARCH_SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEEDS = [42, 43, 44, 45, 46]

EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

with BASE_CONFIG.open() as f:
    base_config = json.load(f)

total = len(BUDGETS) * len(SEARCH_SEEDS)
completed = 0

for budget in BUDGETS:
    for seed in SEARCH_SEEDS:

        config = base_config.copy()

        config["split_seeds"] = SPLIT_SEEDS
        config["candidate_budget"] = budget
        config["search_seed"] = seed
        config["gap_mode"] = "structural_holdout"
        config["report_repair_outcomes"] = True

        name = f"budget_{budget}_seed_{seed}"

        config_path = CONFIG_DIR / f"{name}.json"
        output_dir = EXPERIMENT_DIR / name

        with config_path.open("w") as f:
            json.dump(config, f, indent=2)

        print(
            f"\nExperiment {completed + 1}/{total}: "
            f"budget={budget}, seed={seed}",
            flush=True
        )

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "benchmark_runner.py"),
                "--mode", "benchmark",
                "--config", str(config_path),
                "--datasets", "wdbc", "spambase",
                "--with-search",
                "--output-dir", str(output_dir)
            ],
            cwd=ROOT,
            check=True
        )

        completed += 1

print(f"\nCompleted {completed}/{total} experiments.")
print(f"Results saved to {EXPERIMENT_DIR}")
