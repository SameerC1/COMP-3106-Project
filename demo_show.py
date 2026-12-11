"""Read-only views of the live demo output. Usage: python -B demo_show.py hook|verdicts|why|tried CONDITION|check"""
import sys
import pandas as pd

OUT = "results/demo_live"
GENES = ["restrict_selector", "restrict_oversampling", "drop_duplicates", "restrict_scaler"]
STAGES = ["selector", "oversampling", "duplicates", "scaler"]
METHODS = ["rule_based", "exhaustive", "random_search", "ga"]


def runs():
    d = pd.read_csv(f"{OUT}/benchmark_runs_extended_wdbc.csv")
    d["genes"] = d[GENES].astype(int).astype(str).sum(axis=1)
    return d


def hook():
    """Clean vs scaler_leak: same scores, different flags."""
    d = runs()
    o = d[d.method.eq("original") & d.condition.isin(["clean", "scaler_leak"])]
    t = o.groupby("condition").agg(
        internal_BA=("internal_balanced_accuracy", "mean"),
        holdout_BA=("holdout_balanced_accuracy", "mean"),
        scaler_flagged=("scaler_flagged", "any"),
        rows_scaler_fit_on=("scaler_fit_count", "max"),
    )
    t[["internal_BA", "holdout_BA"]] = (t[["internal_BA", "holdout_BA"]] * 100).round(1)
    print(t.to_string())


def verdicts():
    s = pd.read_csv(f"{OUT}/benchmark_runs_extended_wdbc_summary.csv")
    print(s.pivot(index="condition", columns="method", values="selection_status")[METHODS].to_string())


def why():
    d = runs()
    r = d[d.method.eq("rule_based") & d.proposed & d.split_seed.eq(42)]
    cols = ["condition", "genes", "structurally_clean", "mean_holdout_change_pp", "candidate_status", "rejection_reasons"]
    print(r[cols].round(2).to_string(index=False))


def tried(c):
    d = runs()
    d = d[d.condition.eq(c) & d.split_seed.eq(42) & d.proposed]
    if d.empty:
        sys.exit(f"No condition called {c!r}. Choose from: " + ", ".join(sorted(runs().condition.unique())))
    print(f"Condition: {c}")
    print(d.groupby("method", sort=False).agg(
        tried=("genes", "size"), leak_free=("structurally_clean", "sum"),
        accepted=("accepted", "sum"), tried_genes=("genes", " ".join)).to_string())


def check():
    """Sanity check: the three demo cases give the expected verdicts."""
    d = runs()
    s = pd.read_csv(f"{OUT}/benchmark_runs_extended_wdbc_summary.csv").set_index(["condition", "method"])
    r = d[d.method.eq("rule_based") & d.proposed & d.split_seed.eq(42)].set_index("condition")
    o = d[d.method.eq("original")].groupby("condition")[["internal_balanced_accuracy", "holdout_balanced_accuracy"]].mean()
    tests = [
        ("clean is original_clean", s.loc[("clean", "rule_based"), "selection_status"] == "original_clean"),
        ("all_leaks: 1111 accepted at -0.62 pp",
         r.loc["all_leaks", "genes"] == "1111" and r.loc["all_leaks", "candidate_status"] == "accepted"
         and round(r.loc["all_leaks", "mean_holdout_change_pp"], 2) == -0.62),
        ("combined_leak: 1100 leak-free, rejected at -2.35 pp",
         r.loc["combined_leak", "genes"] == "1100" and bool(r.loc["combined_leak", "structurally_clean"])
         and r.loc["combined_leak", "candidate_status"] == "rejected"
         and round(r.loc["combined_leak", "mean_holdout_change_pp"], 2) == -2.35),
        ("clean and scaler_leak score the same", (o.loc["clean"] - o.loc["scaler_leak"]).abs().max() < 1e-12),
    ]
    for name, ok in tests:
        print(("PASS  " if ok else "FAIL  ") + name)
    if not all(ok for _, ok in tests):
        sys.exit("Something differs: use the backup screenshots.")


if __name__ == "__main__":
    a = sys.argv[1:] or ["help"]
    if a[0] == "tried":
        tried(a[1] if len(a) > 1 else "all_leaks")
    elif a[0] in {"hook", "verdicts", "why", "check"}:
        globals()[a[0]]()
    else:
        print(__doc__)
