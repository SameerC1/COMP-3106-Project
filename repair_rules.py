def repair_edits(flags: set[str]) -> tuple[bool, bool]:
    #map checker flags to (restrict_selector, restrict_oversampling)
    return ("selector" in flags, "oversampling" in flags)


def detect_leaks(fitted, train_ids) -> set[str]:
    #flag any stage without a complete, training-only row trace
    sources={
        "selector": fitted.selector_fit_ids,
        "oversampling": fitted.classifier_source_ids,
    }
    return {
        stage for stage, row_ids in sources.items()
        if row_ids.empty or not row_ids.isin(train_ids).all()
    }
