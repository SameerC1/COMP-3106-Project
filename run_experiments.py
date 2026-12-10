
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

BASE_CONFIG = ROOT / "configs" / "benchmark.json"
EXPERIMENT_DIR = ROOT / "results" / "expanded_experiments"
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
