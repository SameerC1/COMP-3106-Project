#Plot the GA sensitivity figure used in the report (figures/ga_sensitivity.png)
#Compares accepted repair success for the default GA, the population-4 GA and random search
#Needs analyze_experiments.py to have been run for both experiment folders first
#Usage: python plot_ga_sensitivity.py

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "results" / "expanded_experiments" / "analysis" / "seed_variation.csv"
POP4 = ROOT / "results" / "ga_population4_experiments" / "analysis" / "seed_variation.csv"
OUTPUT = ROOT / "results" / "figures" / "ga_sensitivity.png"

default=pd.read_csv(DEFAULT)
pop4=pd.read_csv(POP4)

#random search is identical in both runs, so it is taken from the default run
series=[
    (default, "ga", "GA, population 2, mutation 0.5 (default)", "o"),
    (pop4, "ga", "GA, population 4, mutation 0.25", "s"),
    (default, "random_search", "Random search", "^"),
]

plt.figure(figsize=(7, 4.2))

for table, method, label, marker in series:
    rows=table[table["method"] == method].sort_values("experiment_budget")
    plt.errorbar(
        rows["experiment_budget"],
        rows["mean_success_pct"],
        yerr=rows["std_success_pct"],
        marker=marker,
        capsize=4,
        label=label
    )

#exhaustive and rule-based search are flat at their accepted success rate
reference=default[default["method"] == "exhaustive"]["mean_success_pct"].iloc[0]
plt.axhline(reference, color="grey", linestyle="--", label="Exhaustive and rule-based")

plt.xlabel("Candidate budget")
plt.ylabel("Accepted repair success (%)")
plt.xticks(sorted(set(default["experiment_budget"]) | set(pop4["experiment_budget"])))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT, dpi=200)
print(f"Saved {OUTPUT}")
