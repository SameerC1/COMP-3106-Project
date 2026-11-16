"""Build the clean baseline and fit traced variants for either dataset."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.tree import DecisionTreeClassifier

from leak_injector import leaky_oversample_positions, leaky_selector_fit_data


MODEL_SEED = 42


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

    def predict(self, X):
        return self.classifier.predict(self.selector.transform(X))


def fit_pipeline(X_train,y_train,X_internal,y_internal,*,feature_selection_leak=False,oversampling_leak=False,random_state=MODEL_SEED):
    #fit from scratch and retain the original row IDs used at each fit step
    #features and labels must be indexed by their original row IDs
    #Restrict a step to training by setting its leak flag to False and refitting
    
    if not (X_train.index.equals(y_train.index) and X_internal.index.equals(y_internal.index)):
        raise ValueError("Features and labels must be aligned by row ID in both partitions.")
    fit_ids=X_train.index.append(X_internal.index)
    if not fit_ids.is_unique or fit_ids.hasnans:
        raise ValueError("Training and internal validation need distinct, nonmissing row IDs.")

    steps=make_clean_pipeline(random_state=random_state).named_steps
    selector=steps["select"]
    sampler=steps["oversample"]
    classifier=steps["classifier"]

    X_selection, y_selection=X_train, y_train
    if feature_selection_leak:
        X_selection, y_selection=leaky_selector_fit_data(
            X_train, y_train, X_internal, y_internal
        )
    selector.fit(X_selection, y_selection)

    X_sources=selector.transform(X_train)
    y_sources=y_train
    sampler.fit_resample(X_sources, y_train)
    source_positions=sampler.sample_indices_
    if oversampling_leak:
        source_positions=leaky_oversample_positions(
            source_positions, y_train, y_internal, random_state=random_state
        )
        X_sources=np.concatenate([X_sources, selector.transform(X_internal)])
        y_sources=pd.concat([y_train, y_internal])

    # Select training features, labels, and trace IDs from the same positions.
    fit_labels = y_sources.iloc[source_positions]
    classifier.fit(X_sources[source_positions], fit_labels)
    return FittedPipeline(selector, classifier, X_selection.index, fit_labels.index)
