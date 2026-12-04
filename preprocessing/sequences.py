"""Load dated financial observations and build company-level histories."""

import csv
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path

METADATA = ("company_id", "as_of_date", "label", "label_end_date")


@dataclass(frozen=True)
class Observation:
    company_id: str
    as_of_date: date
    features: tuple[float, ...]
    label: int | None
    label_end_date: date | None


@dataclass(frozen=True)
class Window:
    target: Observation
    history: tuple[Observation, ...]


def parse_date(value: str) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError(f"Expected a YYYY-MM-DD date, got {value!r}")
    return parsed


def read_observations(path: Path, features: list[str]) -> list[Observation]:
    if not features or len(set(features)) != len(features) or set(features).intersection(METADATA):
        raise ValueError("Provide distinct feature columns separate from the four metadata columns.")
    required = set(METADATA).union(features)
    observations = []

    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        if len(columns) != len(set(columns)):
            raise ValueError("The CSV has duplicate column names.")

        for row in reader:
            try:
                if None in row or any(row[name] is None for name in required):
                    raise ValueError("row does not match the CSV header")
                company_id = row["company_id"].strip()
                if not company_id:
                    raise ValueError("company_id is empty")
                as_of = parse_date(row["as_of_date"].strip())
                values = tuple(float(row[name]) for name in features)
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("feature values must be finite")

                label_value = row["label"].strip()
                end_value = row["label_end_date"].strip()
                if label_value or end_value:
                    if label_value not in {"0", "1"} or not end_value:
                        raise ValueError("provide label 0 or 1 together with label_end_date")
                    label = int(label_value)
                    label_end = parse_date(end_value)
                    if label_end <= as_of:
                        raise ValueError("label_end_date must follow as_of_date")
                else:
                    label = label_end = None
                observations.append(Observation(company_id, as_of, values, label, label_end))
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    return observations


def build_windows(observations: list[Observation], window_size: int) -> list[Window]:
    if window_size < 1:
        raise ValueError("Window size must be positive.")
    by_company = defaultdict(list)
    for row in observations:
        by_company[row.company_id].append(row)

    windows = []
    for company_id, rows in by_company.items():
        history = deque(maxlen=window_size)
        for row in sorted(rows, key=lambda observation: observation.as_of_date):
            if history and row.as_of_date == history[-1].as_of_date:
                raise ValueError(f"Duplicate observation for {company_id} on {row.as_of_date}.")
            history.append(row)
            if row.label is not None and len(history) == window_size:
                windows.append(Window(row, tuple(history)))
    return sorted(windows, key=lambda window: (window.target.as_of_date, window.target.company_id))
