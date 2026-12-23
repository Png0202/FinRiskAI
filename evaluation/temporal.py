"""Chronological splits with a gap for labels to finish before each cutoff."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import math

from preprocessing.sequences import Observation, Window

MAX_WINDOW = 60


@dataclass(frozen=True)
class SplitBucket:
    as_of_date: date
    label_end_date: date
    seq_len: int
    total: int
    positive: int
    negative: int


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


def validate_split_ratios(
    train_pct: float, val_pct: float, test_pct: float
) -> tuple[float, float, float]:
    values = (float(train_pct), float(val_pct), float(test_pct))
    if any(not math.isfinite(v) or v < 1.0 or v > 98.0 for v in values):
        raise ValueError(
            "Tỷ lệ Training Set, Validation Set và Testing Set phải nằm trong khoảng 1–98%."
        )
    if abs(sum(values) - 100.0) > 1e-6:
        raise ValueError(
            "Tổng tỷ lệ Training Set, Validation Set và Testing Set phải đúng bằng 100%."
        )
    return values


def windows_to_buckets(
    observations: list[Observation], max_window: int = MAX_WINDOW
) -> list[SplitBucket]:
    by_company: dict[str, list[Observation]] = defaultdict(list)
    for row in observations:
        by_company[row.company_id].append(row)

    counts: dict[tuple[date, date, int], list[int]] = defaultdict(lambda: [0, 0, 0])
    for company_id, rows in by_company.items():
        previous_date: date | None = None
        for idx, row in enumerate(sorted(rows, key=lambda obs: obs.as_of_date), start=1):
            if previous_date == row.as_of_date:
                raise ValueError(f"Duplicate observation for {company_id} on {row.as_of_date}.")
            previous_date = row.as_of_date
            if row.label not in (0, 1) or row.label_end_date is None:
                continue
            bucket = counts[(row.as_of_date, row.label_end_date, min(idx, max_window))]
            bucket[0] += 1
            if row.label == 1:
                bucket[1] += 1
            else:
                bucket[2] += 1

    return [
        SplitBucket(as_of, end, seq_len, total, pos, neg)
        for (as_of, end, seq_len), (total, pos, neg) in sorted(counts.items())
    ]


def _resolve_grouped_entries(
    grouped: dict[tuple[date, date], tuple[int, int, int]],
    ratios: tuple[float, float, float],
) -> dict:
    train_pct, val_pct, test_pct = validate_split_ratios(*ratios)
    if not grouped:
        raise ValueError("Không đủ quan sát có nhãn cho độ dài cửa sổ đã chọn.")

    p_train, p_val, p_test = train_pct / 100.0, val_pct / 100.0, test_pct / 100.0
    observed_through = max(end for _, end in grouped)
    unique_dates = sorted({as_of for as_of, _ in grouped})
    num_dates = len(unique_dates)
    if num_dates < 3:
        raise ValueError(
            "Cần ít nhất 3 mốc thời gian khác nhau để chia Training Set, Validation Set và Testing Set."
        )

    date_index = {day: idx for idx, day in enumerate(unique_dates)}
    train_diff = [0] * (num_dates + 1)
    by_date_totals = [0] * num_dates
    entries_by_idx: list[list[tuple[date, int]]] = [[] for _ in range(num_dates)]

    for (as_of, end), (total, _pos, _neg) in grouped.items():
        idx = date_index[as_of]
        by_date_totals[idx] += total
        entries_by_idx[idx].append((end, total))
        first_valid_v = bisect_right(unique_dates, end)
        if first_valid_v < num_dates:
            train_diff[first_valid_v] += total

    n_train = [0] * num_dates
    running_train = 0
    for idx in range(num_dates):
        running_train += train_diff[idx]
        n_train[idx] = running_train

    n_test = [0] * num_dates
    running_test = 0
    for idx in range(num_dates - 1, -1, -1):
        running_test += by_date_totals[idx]
        n_test[idx] = running_test

    best_choice: tuple[float, int, int, int] | None = None
    for t_idx in range(2, num_dates):
        test_cut = unique_dates[t_idx]
        test_count = n_test[t_idx]
        if test_count <= 0:
            continue
        val_count = 0
        for v_idx in range(t_idx - 1, 0, -1):
            for end, total in entries_by_idx[v_idx]:
                if end < test_cut:
                    val_count += total
            train_count = n_train[v_idx]
            if train_count <= 0 or val_count <= 0:
                continue
            retained = train_count + val_count + test_count
            error = (
                abs(train_count / retained - p_train)
                + abs(val_count / retained - p_val)
                + abs(test_count / retained - p_test)
            )
            candidate = (round(error, 12), -retained, v_idx, t_idx)
            if best_choice is None or candidate < best_choice:
                best_choice = candidate

    if best_choice is None:
        raise ValueError(
            "Không tìm được mốc chia thời gian tạo đủ 3 tập khác rỗng mà không rò rỉ kỳ nhãn."
        )

    _, _, best_v, best_t = best_choice
    validation_start = unique_dates[best_v]
    test_start = unique_dates[best_t]

    accum = {
        name: {"dates": [], "samples": 0, "positive": 0, "negative": 0}
        for name in ("train", "validation", "test")
    }
    total_windows = 0
    for (as_of, end), (total, pos, neg) in grouped.items():
        if end > observed_through:
            continue
        total_windows += total
        target_split: str | None = None
        if as_of < validation_start:
            if end < validation_start:
                target_split = "train"
        elif as_of < test_start:
            if end < test_start:
                target_split = "validation"
        else:
            target_split = "test"
        if target_split is not None:
            slot = accum[target_split]
            slot["dates"].append(as_of)
            slot["samples"] += total
            slot["positive"] += pos
            slot["negative"] += neg

    retained_windows = sum(slot["samples"] for slot in accum.values())
    splits_summary = {}
    for name, slot in accum.items():
        splits_summary[name] = {
            "start_date": min(slot["dates"]),
            "end_date": max(slot["dates"]),
            "samples": slot["samples"],
            "actual_pct": 100.0 * slot["samples"] / retained_windows,
            "positive": slot["positive"],
            "negative": slot["negative"],
        }

    return {
        "validation_start": validation_start,
        "test_start": test_start,
        "observed_through": observed_through,
        "total_windows": total_windows,
        "retained_windows": retained_windows,
        "excluded_windows": total_windows - retained_windows,
        "splits": splits_summary,
    }


def resolve_temporal_split_by_ratios(
    windows: list[Window], ratios: tuple[float, float, float]
) -> dict:
    validate_split_ratios(*ratios)
    grouped: dict[tuple[date, date], list[int]] = defaultdict(lambda: [0, 0, 0])
    for window in windows:
        target = window.target
        if target.label not in (0, 1) or target.label_end_date is None:
            continue
        slot = grouped[(target.as_of_date, target.label_end_date)]
        slot[0] += 1
        if target.label == 1:
            slot[1] += 1
        else:
            slot[2] += 1
    return _resolve_grouped_entries(
        {key: (vals[0], vals[1], vals[2]) for key, vals in grouped.items()},
        ratios,
    )


def resolve_split_from_buckets(
    buckets: list[SplitBucket],
    window_size: int,
    ratios: tuple[float, float, float],
) -> dict:
    if window_size < 1:
        raise ValueError("Window size must be positive.")
    validate_split_ratios(*ratios)
    grouped: dict[tuple[date, date], list[int]] = defaultdict(lambda: [0, 0, 0])
    for bucket in buckets:
        if bucket.seq_len < window_size:
            continue
        slot = grouped[(bucket.as_of_date, bucket.label_end_date)]
        slot[0] += bucket.total
        slot[1] += bucket.positive
        slot[2] += bucket.negative
    return _resolve_grouped_entries(
        {key: (vals[0], vals[1], vals[2]) for key, vals in grouped.items()},
        ratios,
    )
