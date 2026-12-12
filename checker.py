
"""Audit recorded fit-source row IDs without using injection labels."""
import pandas as pd


def audit_sources(fitted, train_ids):
    """Check which rows each traced step was fitted on.

    A stage is clean when its recorded fit IDs are all training IDs and cover
    the whole training partition. Returns one report dict per stage.
    """
    train = pd.Index(train_ids)

    if train.empty or train.hasnans or not train.is_unique:
        raise ValueError('Training IDs must be nonempty, unique and nonmissing')

    report = {}

    for stage, attribute in [
        ('selector', 'selector_fit_ids'),
        ('oversampling', 'classifier_source_ids')
    ]:
        raw = getattr(fitted, attribute, None)
        ids = pd.Index([] if raw is None else raw)

        unauthorized = ids[~ids.isin(train) | ids.isna()]
        missing = train[~train.isin(ids)]

        report[stage] = {
            'clean': not ids.empty and unauthorized.empty and missing.empty,
            'trace_missing': ids.empty,
            'unauthorized_ids': unauthorized.unique().tolist(),
            'unauthorized_count': len(unauthorized),
            'missing_training_ids': missing.tolist(),
        }

    scaler = getattr(fitted, 'scaler', None)
    scaler_raw = getattr(fitted, 'scaler_fit_ids', None)

    if scaler is None and scaler_raw is None:
        report['scaler'] = {
            'clean': True,
            'trace_missing': False,
            'unauthorized_ids': [],
            'unauthorized_count': 0,
            'missing_training_ids': [],
        }

    else:
        ids = pd.Index([] if scaler_raw is None else scaler_raw)

        unauthorized = ids[~ids.isin(train) | ids.isna()]
        missing = train[~train.isin(ids)]

        report['scaler'] = {
            'clean': (
                scaler is not None
                and not ids.empty
                and ids.is_unique
                and unauthorized.empty
                and missing.empty
            ),
            'trace_missing': ids.empty,
            'unauthorized_ids': unauthorized.unique().tolist(),
            'unauthorized_count': len(unauthorized),
            'missing_training_ids': missing.tolist(),
        }

    duplicate_raw = getattr(fitted, 'duplicate_overlap_ids', None)
    overlap = pd.Index([] if duplicate_raw is None else duplicate_raw)

    report['duplicates'] = {
        'clean': overlap.empty,
        'trace_missing': duplicate_raw is None,
        'unauthorized_ids': overlap.unique().tolist(),
        'unauthorized_count': len(overlap),
        'missing_training_ids': [],
    }

    return report


def detect_leaks(fitted, train_ids):
    """Return the set of stage names that are not clean (the leakage flags)."""
    return {
        stage for stage, result in audit_sources(fitted, train_ids).items()
        if not result['clean']
    }
