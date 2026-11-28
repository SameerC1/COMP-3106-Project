"""Inject controlled leaks into a benchmark's internal validation partition."""

import numpy as np
import pandas as pd


def leaky_selector_fit_data(X_train, y_train, X_internal, y_internal):
    #fit selector on training and internal validation
    return pd.concat([X_train, X_internal]), pd.concat([y_train, y_internal])


def copy_validation_rows(train, y, val, vy, used, *, seed):
    #give each copy its own unused training id
    if val.empty:
        raise ValueError("Duplicate injection needs an internal-validation row.")
    n=max(1, len(val)//10)
    rng=np.random.default_rng(seed)
    pos=np.sort(rng.choice(len(val), n, replace=False))
    pool=pd.RangeIndex(-1, -len(used)-n-1, -1)
    ids=pool[~pool.isin(used)][:n].rename(train.index.name)
    donors=pd.Series(val.index.take(pos), index=ids, name="donor_id")
    train=pd.concat([train, val.iloc[pos].set_axis(ids)])
    y=pd.concat([y, vy.iloc[pos].set_axis(ids)])
    return train, y, donors


def duplicate_overlap_ids(train, val):
    #group raw features before scaling or selection
    rows=pd.concat([train, val])
    groups=rows.groupby(list(rows.columns), sort=False, dropna=False).ngroup()
    left=pd.Index(groups.iloc[:len(train)])
    right=pd.Index(groups.iloc[len(train):])
    return rows.index[groups.isin(left.intersection(right))]


def leaky_oversample_positions(sample_indices, y_train, y_internal, *, random_state):
    #replace half the added copies with same-label donors
    #training rows come first in the source pool
    #keep all original training rows and class totals
    n_train=len(y_train)
    positions=sample_indices.copy()
    added=np.arange(n_train, len(positions))
    if added.size==0:
        raise ValueError("The oversampling leak needs at least one added training copy.")

    added_labels=y_train.to_numpy()[positions[added]]
    val_labels=y_internal.to_numpy()
    rng=np.random.default_rng(random_state)

    for label in np.unique(added_labels):
        copies=added[added_labels==label]
        donors=np.flatnonzero(val_labels==label)+n_train
        if donors.size==0:
            raise ValueError(f"Internal validation needs a row of class {label!r}.")

        n_swaps=max(1, len(copies)//2)
        swaps=rng.choice(copies, size=n_swaps, replace=False)
        positions[swaps]=rng.choice(
            donors, size=n_swaps, replace=len(donors)<n_swaps
        )

    return positions
