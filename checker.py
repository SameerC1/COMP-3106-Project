"""Audit recorded fit-source row IDs without using injection labels."""
import pandas as pd


def audit_sources(fitted, train_ids):
    train = pd.Index(train_ids)
    if train.empty or train.hasnans or not train.is_unique:
        raise ValueError('Training IDs must be nonempty, unique and nonmissing')
    report = {}
    for stage, attribute in [('selector', 'selector_fit_ids'),
                             ('oversampling', 'classifier_source_ids')]:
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
    return report


def detect_leaks(fitted, train_ids):
    return {stage for stage, result in audit_sources(fitted, train_ids).items()
            if not result['clean']}
