"""Chronological splits with a gap for labels to finish before each cutoff."""

from datetime import date

from preprocessing.sequences import Window


def split_windows(
    windows: list[Window], validation_start: date, test_start: date, observed_through: date
) -> dict[str, list[Window]]:
    if not validation_start < test_start <= observed_through:
        raise ValueError("Require validation start < test start <= observation cutoff.")
    splits = {"train": [], "validation": [], "test": []}
    for window in windows:
        target = window.target
        if target.label_end_date is None or target.label_end_date > observed_through:
            continue
        if target.as_of_date < validation_start:
            if target.label_end_date < validation_start:
                splits["train"].append(window)
        elif target.as_of_date < test_start:
            if target.label_end_date < test_start:
                splits["validation"].append(window)
        else:
            splits["test"].append(window)
    return splits
