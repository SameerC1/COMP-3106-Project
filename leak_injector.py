"""Inject controlled leaks into a benchmark's internal validation partition."""

import numpy as np
import pandas as pd


def leaky_selector_fit_data(X_train, y_train, X_internal, y_internal):
    #expose selector to internal-validation features and labels
    return pd.concat([X_train, X_internal]), pd.concat([y_train, y_internal])


def leaky_oversample_positions(sample_indices, y_train, y_internal, *, random_state):
    #replace half the added copies per class with same-label validation rows
    #positions refer to a pool ordered as training rows followed by internal
    #validation rows. The initial training rows and class totals are preserved
    n_train=len(y_train)
    positions=sample_indices.copy()
    added_positions=np.arange(n_train, len(positions))
    if added_positions.size==0:
        raise ValueError("The oversampling leak needs at least one added training copy.")

    added_labels=y_train.to_numpy()[positions[added_positions]]
    internal_labels=y_internal.to_numpy()
    rng=np.random.default_rng(random_state)

    for label in np.unique(added_labels):
        copies=added_positions[added_labels == label]
        donors=np.flatnonzero(internal_labels == label) + n_train
        if donors.size==0:
            raise ValueError(f"Internal validation needs a row of class {label!r}.")

        n_replacements=max(1, len(copies) // 2)
        swaps=rng.choice(copies, size=n_replacements, replace=False)
        positions[swaps]=rng.choice(
            donors, size=n_replacements, replace=len(donors) < n_replacements
        )

    return positions
