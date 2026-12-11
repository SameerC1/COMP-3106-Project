"""Build the clean baseline and fit traced variants for either dataset."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from leak_injector import (
    copy_validation_rows, duplicate_overlap_ids, leaky_oversample_positions,
    leaky_selector_fit_data,
)


MODEL_SEED=42
REPAIR_GENES=("restrict_selector", "restrict_oversampling", "drop_duplicates", "restrict_scaler")


def repair_bits(edits, size):
    bits=tuple(edits)
    if len(bits)!=size or any(b not in (False, True) for b in bits):
        raise ValueError(f"Expected {size} binary repair genes.")
    return tuple(map(bool, bits))


def make_clean_pipeline(*, random_state=MODEL_SEED):
    """Return the same fresh pipeline used for the WDBC notebook baseline."""
    return Pipeline([
        ("select", SelectKBest(score_func=f_classif, k=10)),
        ("oversample", RandomOverSampler(random_state=random_state)),
        ("classifier", DecisionTreeClassifier(max_depth=5, random_state=random_state)),
    ])


@dataclass(frozen=True)
class FittedPipeline:
    selector: SelectKBest
    classifier: DecisionTreeClassifier
    selector_fit_ids: pd.Index
    classifier_source_ids: pd.Index
    train_ids: pd.Index|None=None
    scaler: StandardScaler|None=None
    scaler_fit_ids: pd.Index|None=None
    duplicate_overlap_ids: pd.Index=field(default_factory=lambda: pd.Index([]))
    copy_sources: pd.Series=field(default_factory=lambda: pd.Series(dtype=object))

    def predict(self, X):
        if self.scaler is not None:
            X=self.scaler.transform(X)
        return self.classifier.predict(self.selector.transform(X))


def fit_pipeline(X_train, y_train, X_internal, y_internal, *, X_holdout=None,
                 feature_selection_leak=False, oversampling_leak=False,
                 duplicate_leak=False, scaler_leak=False, drop_duplicates=False,
                 restrict_scaler=False, edits=None, random_state=MODEL_SEED):
    #decode the chromosome into repair flags and switch off repaired leaks
    if edits is not None:
        if drop_duplicates or restrict_scaler:
            raise ValueError("Supply repairs through edits or individual flags.")
        sel, over, drop_duplicates, restrict_scaler=repair_bits(edits, len(REPAIR_GENES))
        feature_selection_leak=feature_selection_leak and not sel
        oversampling_leak=oversampling_leak and not over

    #validate inputs: aligned labels, holdout when needed, matching columns, unique row IDs
    if not (X_train.index.equals(y_train.index) and X_internal.index.equals(y_internal.index)):
        raise ValueError("Features and labels must be aligned by row ID in both partitions.")
    if X_holdout is None and (duplicate_leak or drop_duplicates or scaler_leak):
        raise ValueError("Supply holdout features for duplicate or scaler experiments.")
    frames=[X_internal] if X_holdout is None else [X_internal, X_holdout]
    if any(not X_train.columns.equals(x.columns) for x in frames):
        raise ValueError("All feature frames must have the same columns in the same order.")
    val=pd.concat(frames)
    used=X_train.index.append(val.index)
    if not used.is_unique or used.hasnans:
        raise ValueError("Development partitions need distinct, nonmissing row IDs.")

    #duplicate leak: copy validation rows into training under new IDs
    raw=X_train
    donors=pd.Series(dtype=object, name="donor_id")
    if duplicate_leak:
        X_train, y_train, donors=copy_validation_rows(
            X_train, y_train, X_internal, y_internal, used, seed=random_state
        )

    #duplicate repair: drop training rows that match validation rows
    overlap=duplicate_overlap_ids(X_train, val)
    if drop_duplicates and len(overlap):
        keep=~X_train.index.isin(overlap)
        X_train, y_train=X_train.loc[keep], y_train.loc[keep]
        if y_train.nunique()<2:
            raise ValueError("Duplicate removal leaves fewer than two training classes.")
        overlap=duplicate_overlap_ids(X_train, val)

    #scaler leak: fit on all development rows, or only training rows if repaired
    scaler=None
    scale_ids=None
    if scaler_leak:
        #fit once on the original development rows
        scale_x=X_train if restrict_scaler else pd.concat([raw, val])
        scaler=StandardScaler().set_output(transform="pandas").fit(scale_x)
        scale_ids=scale_x.index
        X_train=scaler.transform(X_train)
        X_internal=scaler.transform(X_internal)

    #get fresh selector, oversampler and classifier from the clean pipeline
    steps=make_clean_pipeline(random_state=random_state).named_steps
    selector=steps["select"]
    sampler=steps["oversample"]
    clf=steps["classifier"]

    #feature selection: fit on training rows, or training plus internal if leaky
    X_sel, y_sel=X_train, y_train
    if feature_selection_leak:
        X_sel, y_sel=leaky_selector_fit_data(
            X_train, y_train, X_internal, y_internal
        )
    selector.fit(X_sel, y_sel)

    #oversampling: pick row positions to copy, pulling in internal rows if leaky
    X_src=selector.transform(X_train)
    y_src=y_train
    sampler.fit_resample(X_src, y_train)
    src_pos=sampler.sample_indices_
    if oversampling_leak:
        src_pos=leaky_oversample_positions(
            src_pos, y_train, y_internal, random_state=random_state
        )
        X_src=np.concatenate([X_src, selector.transform(X_internal)])
        y_src=pd.concat([y_train, y_internal])

    #align fit features, labels and source ids
    fit_y=y_src.iloc[src_pos]
    clf.fit(X_src[src_pos], fit_y)

    #return the fitted model plus row traces the checker reads
    return FittedPipeline(
        selector, clf, X_sel.index, fit_y.index,
        train_ids=X_train.index, scaler=scaler, scaler_fit_ids=scale_ids,
        duplicate_overlap_ids=overlap, copy_sources=donors,
    )
