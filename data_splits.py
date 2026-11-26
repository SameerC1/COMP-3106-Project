"""Create and reuse the saved partitions for WDBC and Spambase."""

from typing import Iterable
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import check_random_state


PARTITIONS=("train", "internal_val", "holdout_val", "final_test")
SPLITS_DIR=Path(__file__).resolve().parent / "splits"
DEFAULT_SPLIT_SEED = 42
FINAL_TEST_SEED = 42
DEFAULT_DEVELOPMENT_SEEDS = (42, 43, 44)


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
    #check that the CSV assigns every row ID to one of the four partitions
    required_columns={"row_id", "group_id", "partition"}
    if not required_columns.issubset(assignments.columns):
        raise ValueError("Split CSV must contain row_id, group_id, and partition.")
    if not assignments["row_id"].is_unique or set(assignments["row_id"]) != set(row_ids):
        raise ValueError("The split must assign each dataset row ID exactly once.")
    if set(assignments["partition"]) != set(PARTITIONS):
        raise ValueError(f"Expected the four partitions {PARTITIONS}.")

    #align assignments by row ID so identical feature rows can be checked together
    partition=assignments.set_index("row_id").loc[row_ids, "partition"].to_numpy()
    parts_per_group=pd.Series(partition).groupby(groups.to_numpy()).nunique()
    if parts_per_group.gt(1).any():
        raise ValueError("Identical feature rows cross partition boundaries.")

    #check that every partition has examples from every class
    class_counts = pd.crosstab(partition, y.to_numpy())
    if class_counts.eq(0).any().any():
        raise ValueError("Every partition must contain examples from every class.")


def _stratified_group_folds(X, y, groups, n_splits, seed):
    #shuffle the group order while keeping each group's rows together
    group_ids, group_positions = np.unique(groups, return_inverse=True)
    order = check_random_state(seed).permutation(len(group_ids))
    shuffled_groups = np.argsort(order)[group_positions]

    #keep the chosen group order when the splitter balances the classes
    splitter = StratifiedGroupKFold(n_splits=n_splits)
    return splitter.split(X, y, shuffled_groups)


def make_splits(X, y, row_ids, seed=DEFAULT_SPLIT_SEED, *, final_test_ids=None):
    """Return assignments targeting 45% train, 15% internal, 20% holdout, 20% test.

    Changing seed changes the development partitions. The final test partition
    uses FINAL_TEST_SEED and stays fixed for the same input data and row order.
    Pass final_test_ids to reuse the test rows from an existing split.
    """
    #group identical feature rows so they stay in the same partition
    groups = _feature_groups(X, y, row_ids)

    if final_test_ids is None:
        #reserve one of five group aware folds as the final test partition
        final_folds = _stratified_group_folds(X, y, groups, n_splits=5, seed=FINAL_TEST_SEED)
        development, final_test = next(final_folds)
    else:
        #keep the saved test rows when generating another development split
        final_test_ids = set(final_test_ids)
        if not 0 < len(final_test_ids) < len(row_ids) or not final_test_ids.issubset(row_ids):
            raise ValueError("Final-test row IDs must be a nonempty proper subset of the dataset.")
        is_final_test = row_ids.isin(final_test_ids).to_numpy()
        development = np.flatnonzero(~is_final_test)
        final_test = np.flatnonzero(is_final_test)

    #start the assignment table and mark the reserved rows as final_test
    assignments=pd.DataFrame({
        "row_id": row_ids.to_numpy(),
        "group_id": groups.to_numpy(),
        "partition": "",
    })
    assignments.loc[final_test, "partition"] = "final_test"

    #use the development seed to split the remaining rows into 16 folds
    folds = _stratified_group_folds(
        X.iloc[development], y.iloc[development], groups.iloc[development],
        n_splits=16, seed=seed,
    )

    #map the fold positions back to the original dataset rows
    fold_partitions=["train"]*9+["internal_val"]*3+["holdout_val"]*4
    for partition, (_, fold_rows) in zip(fold_partitions, folds):
        original_rows=development[fold_rows]
        assignments.loc[original_rows, "partition"]=partition

    #check the completed split before returning it
    _validate_splits(assignments, y, row_ids, groups)
    return assignments


def load_splits(csv_path, X, y, row_ids):
    """Read saved assignments and check them against the loaded dataset."""
    #rebuild the groups from the current data so the saved split can be checked
    assignments=pd.read_csv(csv_path)
    groups=_feature_groups(X, y, row_ids)
    _validate_splits(assignments, y, row_ids, groups)
    return assignments


def get_partition(X, y, row_ids, assignments, partition):
    """Return the features and labels for one partition, matched by row ID."""
    if partition not in PARTITIONS:
        raise ValueError(f"Choose a partition from {PARTITIONS}.")

    #look up features and labels by row ID in the order stored in the split
    selected_ids=assignments.loc[assignments["partition"].eq(partition), "row_id"]
    return X.set_axis(row_ids).loc[selected_ids], y.set_axis(row_ids).loc[selected_ids]


def split_filename(dataset, seed):
    """Keep the original filenames for the default development split."""
    #give the other seeds separate CSVs by adding the seed to the name
    suffix = "" if seed == DEFAULT_SPLIT_SEED else f"_seed{seed}"
    return f"{dataset}{suffix}.csv"


def main(seeds: Iterable[int] = DEFAULT_DEVELOPMENT_SEEDS) -> None:
    """Create or reuse splits for the given development seeds and print the class counts."""
    from dataset_loader import load_spambase, load_wdbc

    #store the requested seeds so the same list can be used for both datasets
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("Supply at least one development split seed.")

    #process the default split first to get the reference final-test rows
    seeds_to_check = tuple(dict.fromkeys((DEFAULT_SPLIT_SEED, *seeds)))

    #create the splits directory and load each dataset once
    SPLITS_DIR.mkdir(exist_ok=True)
    for name, loader in (("wdbc", load_wdbc), ("spambase", load_spambase)):
        X, y, row_ids = loader()
        final_test_reference = None

        for seed in seeds_to_check:
            #load and validate a saved split or generate the assignments in memory
            csv_path = SPLITS_DIR / split_filename(name, seed)
            already_saved = csv_path.exists()
            if already_saved:
                assignments = load_splits(csv_path, X, y, row_ids)
            else:
                assignments = make_splits(X, y, row_ids, seed=seed, final_test_ids=final_test_reference)

            #check that every seed reserves the same final-test row IDs
            test_ids = set(assignments.loc[assignments["partition"].eq("final_test"), "row_id"])
            if final_test_reference is None:
                final_test_reference = test_ids
            elif test_ids != final_test_reference:
                raise ValueError(
                    f"{csv_path} reserves different final-test rows than seed {DEFAULT_SPLIT_SEED}."
                )

            #skip saving the reference split if the caller requested only other seeds
            if seed not in seeds:
                continue
            if already_saved:
                print(f"Reusing {csv_path}")
            else:
                assignments.to_csv(csv_path, index=False, mode="x")
                print(f"Saved {csv_path}")

            #print the counts for each class and the total size of each partition
            partition = assignments.set_index("row_id").loc[row_ids, "partition"]
            counts = pd.crosstab(partition.to_numpy(), y.to_numpy())
            counts["total"] = counts.sum(axis=1)
            print(counts.reindex(PARTITIONS).to_string())


if __name__ == "__main__":
    #read the requested seeds and use the full benchmark seed list by default
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_DEVELOPMENT_SEEDS,
        metavar="SEED",
        help="development seeds to process (default: %(default)s)",
    )
    args = parser.parse_args()
    main(seeds=args.seeds)