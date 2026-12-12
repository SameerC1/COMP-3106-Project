from checker import detect_leaks


def repair_edits(flags: set[str], gene_count: int = 2) -> tuple[bool, ...]:
    """Rule-based repair: enable exactly the genes whose stage the checker flagged.

    flags holds checker stage names, e.g. {"selector", "duplicates"}.
    Returns a chromosome in pipelines.REPAIR_GENES order.
    """
    if gene_count not in (2, 4):
        raise ValueError('gene_count must be 2 or 4')

    stages = (
        "selector",
        "oversampling",
        "duplicates",
        "scaler"
    )

    return tuple(stage in flags for stage in stages[:gene_count])