"""Create and reuse the saved partitions for WDBC and Spambase."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PARTITIONS=("train", "internal_val", "holdout_val", "final_test")
SPLITS_DIR=Path(__file__).resolve().parent / "splits"
FINAL_TEST_SEED = 42


def _feature_groups(X, y, row_ids):
    #group identical feature rows after checking the loader outputs align
    if not (X.index.equals(y.index) and X.index.equals(row_ids.index)):
        raise ValueError("X, y, and row_ids must have matching indexes.")
    if row_ids.isna().any() or not row_ids.is_unique:
        raise ValueError("Every row must have a unique, nonmissing row_id.")
    if y.isna().any() or y.nunique() < 2:
        raise ValueError("Labels must be present and include at least two classes.")

    #compare features only so IDs and labels cannot hide matching observations
    return X.groupby(list(X.columns), sort=False, dropna=False).ngroup()


def _validate_splits(assignments, y, row_ids, groups):
    required_columns={"row_id", "group_id", "partition"}
    if not required_columns.issubset(assignments.columns):
        raise ValueError("Split CSV must contain row_id, group_id, and partition.")
    if not assignments["row_id"].is_unique or set(assignments["row_id"]) != set(row_ids):
        raise ValueError("The split must assign each dataset row ID exactly once.")
    if set(assignments["partition"]) != set(PARTITIONS):
        raise ValueError(f"Expected the four partitions {PARTITIONS}.")

    #align assignments with the current dataset before checking groups and labels
    partition=assignments.set_index("row_id").loc[row_ids, "partition"].to_numpy()
    parts_per_group=pd.Series(partition).groupby(groups.to_numpy()).nunique()
    if parts_per_group.gt(1).any():
        raise ValueError("Identical feature rows cross partition boundaries.")

    class_counts = pd.crosstab(partition, y.to_numpy())
    if class_counts.eq(0).any().any():
        raise ValueError("Every partition must contain examples from every class.")


def make_splits(X, y, row_ids, seed=42):
    """Return assignments targeting 45% train, 15% internal, 20% holdout, 20% test.

    Changing seed changes the development partitions. The final test partition
    uses FINAL_TEST_SEED and stays fixed for the same input data and row order.
    """
    groups = _feature_groups(X, y, row_ids)

    #reserve one of five group aware folds as the final test partition
    fin_split=StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=FINAL_TEST_SEED
    )
    development,final_test=next(fin_split.split(X, y, groups))

    assignments=pd.DataFrame({
        "row_id": row_ids.to_numpy(),
        "group_id": groups.to_numpy(),
        "partition": "",
    })
    assignments.loc[final_test, "partition"] = "final_test"

    # The remaining 80% is divided into 16 folds of roughly 5% each.
    dev_split=StratifiedGroupKFold(
        n_splits=16, shuffle=True, random_state=seed
    )
    folds=dev_split.split(
        X.iloc[development], y.iloc[development], groups.iloc[development]
    )
    fold_partitions=["train"]*9+["internal_val"]*3+["holdout_val"]*4
    for partition, (_, fold_rows) in zip(fold_partitions, folds):
        original_rows=development[fold_rows]
        assignments.loc[original_rows, "partition"]=partition

    _validate_splits(assignments, y, row_ids, groups)
    return assignments


def load_splits(csv_path, X, y, row_ids):
    """Read saved assignments and check them against the loaded dataset."""
    assignments=pd.read_csv(csv_path)
    groups=_feature_groups(X, y, row_ids)
    _validate_splits(assignments, y, row_ids, groups)
    return assignments


def get_partition(X, y, row_ids, assignments, partition):
    """Return the features and labels for one partition, matched by row ID."""
    if partition not in PARTITIONS:
        raise ValueError(f"Choose a partition from {PARTITIONS}.")
    selected_ids=assignments.loc[assignments["partition"].eq(partition), "row_id"]
    return X.set_axis(row_ids).loc[selected_ids], y.set_axis(row_ids).loc[selected_ids]


def main():
    from dataset_loader import load_spambase, load_wdbc

    SPLITS_DIR.mkdir(exist_ok=True)
    for name, loader in (("wdbc", load_wdbc), ("spambase", load_spambase)):
        X,y,row_ids=loader()
        csv_path=SPLITS_DIR / f"{name}.csv"
        if csv_path.exists():
            assignments=load_splits(csv_path, X, y, row_ids)
            print(f"Reusing {csv_path}")
        else:
            assignments=make_splits(X, y, row_ids)
            assignments.to_csv(csv_path, index=False, mode="x")
            print(f"Saved {csv_path}")

        partition=assignments.set_index("row_id").loc[row_ids, "partition"]
        counts=pd.crosstab(partition.to_numpy(), y.to_numpy())
        counts["total"]=counts.sum(axis=1)
        print(counts.reindex(PARTITIONS).to_string())


if __name__ == "__main__":
    main()
