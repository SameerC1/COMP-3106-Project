"""Create and reuse the saved partitions for WDBC and Spambase."""

from typing import Iterable
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import check_random_state


PARTITIONS=("train", "internal_val", "holdout_val", "final_test")
SPLITS_DIR=Path(__file__).resolve().parent/"splits"
DEFAULT_SPLIT_SEED=42
FINAL_TEST_SEED=42
DEFAULT_DEVELOPMENT_SEEDS=(42, 43, 44)


def _feature_groups(X, y, row_ids):
    #check that features, labels and row ids align
    if not (X.index.equals(y.index) and X.index.equals(row_ids.index)):
        raise ValueError("X, y, and row_ids must have matching indexes.")
    if row_ids.isna().any() or not row_ids.is_unique:
        raise ValueError("Every row must have a unique, nonmissing row_id.")
    if y.isna().any() or y.nunique()<2:
        raise ValueError("Labels must be present and include at least two classes.")

    #group by features alone
    return X.groupby(list(X.columns), sort=False, dropna=False).ngroup()


def _validate_splits(assignments, y, row_ids, groups):
    #validate the split csv schema and row ids
    req_cols={"row_id", "group_id", "partition"}
    if not req_cols.issubset(assignments.columns):
        raise ValueError("Split CSV must contain row_id, group_id, and partition.")
    if not assignments["row_id"].is_unique or set(assignments["row_id"])!=set(row_ids):
        raise ValueError("The split must assign each dataset row ID exactly once.")
    if set(assignments["partition"])!=set(PARTITIONS):
        raise ValueError(f"Expected the four partitions {PARTITIONS}.")

    #align split membership to check duplicate groups
    partition=assignments.set_index("row_id").loc[row_ids, "partition"].to_numpy()
    part_counts=pd.Series(partition).groupby(groups.to_numpy()).nunique()
    if part_counts.gt(1).any():
        raise ValueError("Identical feature rows cross partition boundaries.")

    #require every class in each partition
    counts=pd.crosstab(partition, y.to_numpy())
    if counts.eq(0).any().any():
        raise ValueError("Every partition must contain examples from every class.")


def _group_folds(X, y, groups, n_splits, seed):
    #shuffle group order without splitting groups
    group_ids, group_pos=np.unique(groups, return_inverse=True)
    order=check_random_state(seed).permutation(len(group_ids))
    shuffled=np.argsort(order)[group_pos]

    #preserve group order during stratification
    splitter=StratifiedGroupKFold(n_splits=n_splits)
    return splitter.split(X, y, shuffled)


def make_splits(X, y, row_ids, seed=DEFAULT_SPLIT_SEED, *, final_test_ids=None):
    """Return assignments targeting 45% train, 15% internal, 20% holdout, 20% test.

    Changing seed changes the development partitions. The final test partition
    uses FINAL_TEST_SEED and stays fixed for the same input data and row order.
    Pass final_test_ids to reuse the test rows from an existing split.
    """
    #keep identical feature rows in the same split
    groups=_feature_groups(X, y, row_ids)

    if final_test_ids is None:
        #reserve one of five folds for final testing
        final_folds=_group_folds(X, y, groups, n_splits=5, seed=FINAL_TEST_SEED)
        dev, test=next(final_folds)
    else:
        #reuse the reserved test rows across seeds
        final_test_ids=set(final_test_ids)
        if not 0<len(final_test_ids)<len(row_ids) or not final_test_ids.issubset(row_ids):
            raise ValueError("Final-test row IDs must be a nonempty proper subset of the dataset.")
        test_mask=row_ids.isin(final_test_ids).to_numpy()
        dev=np.flatnonzero(~test_mask)
        test=np.flatnonzero(test_mask)

    #build assignments and mark the final test rows
    assignments=pd.DataFrame({
        "row_id": row_ids.to_numpy(),
        "group_id": groups.to_numpy(),
        "partition": "",
    })
    assignments.loc[test, "partition"]="final_test"

    #split the development rows into 16 folds
    folds=_group_folds(
        X.iloc[dev], y.iloc[dev], groups.iloc[dev],
        n_splits=16, seed=seed,
    )

    #map development folds to original row positions
    fold_parts=["train"]*9+["internal_val"]*3+["holdout_val"]*4
    for partition, (_, fold_rows) in zip(fold_parts, folds):
        orig_rows=dev[fold_rows]
        assignments.loc[orig_rows, "partition"]=partition

    #validate the completed assignments
    _validate_splits(assignments, y, row_ids, groups)
    return assignments


def load_splits(csv_path, X, y, row_ids):
    """Read saved assignments and check them against the loaded dataset."""
    #rebuild groups to verify saved assignments
    assignments=pd.read_csv(csv_path)
    groups=_feature_groups(X, y, row_ids)
    _validate_splits(assignments, y, row_ids, groups)
    return assignments


def get_partition(X, y, row_ids, assignments, partition):
    """Return the features and labels for one partition, matched by row ID."""
    if partition not in PARTITIONS:
        raise ValueError(f"Choose a partition from {PARTITIONS}.")

    #keep the row order in the split csv
    ids=assignments.loc[assignments["partition"].eq(partition), "row_id"]
    return X.set_axis(row_ids).loc[ids], y.set_axis(row_ids).loc[ids]


def split_filename(dataset, seed):
    """Keep the original filenames for the default development split."""
    #suffix filenames for nondefault seeds
    suffix="" if seed==DEFAULT_SPLIT_SEED else f"_seed{seed}"
    return f"{dataset}{suffix}.csv"


def main(seeds: Iterable[int]=DEFAULT_DEVELOPMENT_SEEDS) -> None:
    """Create or reuse splits for the given development seeds and print the class counts."""
    from dataset_loader import load_spambase, load_wdbc

    #reuse the requested seeds for both datasets
    seeds=tuple(seeds)
    if not seeds:
        raise ValueError("Supply at least one development split seed.")

    #check the default split first for the test ids
    all_seeds=tuple(dict.fromkeys((DEFAULT_SPLIT_SEED, *seeds)))

    #set up the output folder and load each dataset once
    SPLITS_DIR.mkdir(exist_ok=True)
    for name, loader in (("wdbc", load_wdbc), ("spambase", load_spambase)):
        X, y, row_ids=loader()
        test_ref=None

        for seed in all_seeds:
            #load a saved split or build it in memory
            csv_path=SPLITS_DIR/split_filename(name, seed)
            saved=csv_path.exists()
            if saved:
                assignments=load_splits(csv_path, X, y, row_ids)
            else:
                assignments=make_splits(X, y, row_ids, seed=seed, final_test_ids=test_ref)

            #check that every seed reserves the same test rows
            test_ids=set(assignments.loc[assignments["partition"].eq("final_test"), "row_id"])
            if test_ref is None:
                test_ref=test_ids
            elif test_ids!=test_ref:
                raise ValueError(
                    f"{csv_path} reserves different final-test rows than seed {DEFAULT_SPLIT_SEED}."
                )

            #save only the requested seeds
            if seed not in seeds:
                continue
            if saved:
                print(f"Reusing {csv_path}")
            else:
                assignments.to_csv(csv_path, index=False, mode="x")
                print(f"Saved {csv_path}")

            #show class counts and totals by partition
            partition=assignments.set_index("row_id").loc[row_ids, "partition"]
            counts=pd.crosstab(partition.to_numpy(), y.to_numpy())
            counts["total"]=counts.sum(axis=1)
            print(counts.reindex(PARTITIONS).to_string())


if __name__=="__main__":
    #use all development seeds by default
    parser=ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_DEVELOPMENT_SEEDS,
        metavar="SEED",
        help="development seeds to process (default: %(default)s)",
    )
    args=parser.parse_args()
    main(seeds=args.seeds)