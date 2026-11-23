def repair_edits(flags: set[str]) -> tuple[bool, bool]:
    #map checker flags to (restrict_selector, restrict_oversampling)
    return ("selector" in flags, "oversampling" in flags)