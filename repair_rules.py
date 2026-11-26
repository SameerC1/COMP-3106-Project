from checker import detect_leaks


def repair_edits(flags: set[str]) -> tuple[bool, bool]:
    return (
        "selector" in flags,
        "oversampling" in flags
    )
