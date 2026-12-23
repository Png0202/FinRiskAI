"""Measure the installed release. Cache only while file identity is unchanged."""
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path

import duckdb

from evaluation.temporal import MAX_WINDOW, SplitBucket
from preprocessing.sequences import parse_date
from preprocessing.v4finbench import NON_FEATURE_COLUMNS, observation_dates


def parquet_profile(path: Path, *, labeled: bool):
    try:
        stat = path.stat()
        return _measure(path, labeled, stat.st_mtime_ns, stat.st_size)
    except (OSError, duckdb.Error, ValueError):
        return None


@lru_cache(maxsize=8)
def _measure(path, labeled, mtime_ns, size):
    with duckdb.connect() as db:
        data = db.read_parquet(str(path))
        key = next((k for k in ("emis_id", "company_id", "id") if k in data.columns), None)
        if key is None:
            raise ValueError("Missing company identifier")
        numeric = {"FLOAT", "REAL", "DOUBLE", "DECIMAL", "BIGINT", "INTEGER", "SMALLINT",
                   "TINYINT", "HUGEINT", "UBIGINT", "UINTEGER", "USMALLINT", "UTINYINT"}
        features = [name for name, kind in zip(data.columns, data.types)
                    if name not in NON_FEATURE_COLUMNS and str(kind).split("(")[0] in numeric]
        data.create_view("observations")
        labels = ", count(*) filter(where main_label=1), count(*) filter(where main_label=0)" if labeled else ""
        row = db.execute(f'SELECT count(*), count(distinct "{key}"), min(year), max(year){labels} FROM observations').fetchone()
        return dict(filename=path.name, rows=row[0], companies=row[1], first_year=row[2],
                    last_year=row[3], columns=len(data.columns), features=features,
                    positive=row[4] if labeled else None, negative=row[5] if labeled else None)


def parquet_split_buckets(path: Path, horizon_years: int) -> list[SplitBucket] | None:
    try:
        stat = path.stat()
        return list(_parquet_buckets(path, int(horizon_years), stat.st_mtime_ns, stat.st_size))
    except (OSError, duckdb.Error, ValueError):
        return None


@lru_cache(maxsize=16)
def _parquet_buckets(path: Path, horizon_years: int, mtime_ns: int, size: int) -> tuple[SplitBucket, ...]:
    with duckdb.connect() as db:
        data = db.read_parquet(str(path))
        key = next((k for k in ("emis_id", "company_id", "id") if k in data.columns), None)
        if key is None or "year" not in data.columns or "main_label" not in data.columns:
            raise ValueError("Missing identifier, year, or main_label")
        data.create_view("observations")
        rows = db.execute(
            f"""
            WITH numbered_raw AS (
                SELECT "{key}" AS cid, CAST(year AS BIGINT) AS yr,
                       CAST(main_label AS BIGINT) AS lbl, row_number() OVER () AS file_pos
                FROM observations
                WHERE "{key}" IS NOT NULL AND year IS NOT NULL AND main_label IS NOT NULL
            ),
            dedup AS (
                SELECT cid, yr, lbl
                FROM numbered_raw
                QUALIFY row_number() OVER (PARTITION BY cid, yr ORDER BY file_pos DESC) = 1
            ),
            valid AS (
                SELECT cid, yr, lbl,
                       LEAST(row_number() OVER (PARTITION BY cid ORDER BY yr), {MAX_WINDOW}) AS seq_len
                FROM dedup
                WHERE lbl IN (0, 1)
            )
            SELECT yr, seq_len, count(*),
                   count(*) FILTER (WHERE lbl = 1),
                   count(*) FILTER (WHERE lbl = 0)
            FROM valid
            GROUP BY yr, seq_len
            ORDER BY yr, seq_len
            """
        ).fetchall()
    buckets = []
    for yr, seq_len, total, pos, neg in rows:
        as_of, label_end = observation_dates(int(yr), horizon_years)
        buckets.append(SplitBucket(as_of, label_end, int(seq_len), int(total), int(pos), int(neg)))
    return tuple(buckets)


def csv_split_buckets(path: Path) -> list[SplitBucket] | None:
    try:
        stat = path.stat()
        return list(_csv_buckets(path, stat.st_mtime_ns, stat.st_size))
    except (OSError, csv.Error, ValueError, KeyError):
        return None


@lru_cache(maxsize=32)
def _csv_buckets(path: Path, mtime_ns: int, size: int) -> tuple[SplitBucket, ...]:
    by_company = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            company_id = row["company_id"].strip()
            as_of = parse_date(row["as_of_date"].strip())
            label_raw = row["label"].strip()
            end_raw = row["label_end_date"].strip()
            label = int(label_raw) if label_raw in {"0", "1"} and end_raw else None
            end_date = parse_date(end_raw) if label is not None else None
            by_company[company_id].append((as_of, label, end_date))

    counts = defaultdict(lambda: [0, 0, 0])
    for rows in by_company.values():
        for idx, (as_of, label, end_date) in enumerate(sorted(rows, key=lambda r: r[0]), start=1):
            if label is None or end_date is None:
                continue
            slot = counts[(as_of, end_date, min(idx, MAX_WINDOW))]
            slot[0] += 1
            if label == 1:
                slot[1] += 1
            else:
                slot[2] += 1

    return tuple(
        SplitBucket(as_of, end_date, seq_len, total, pos, neg)
        for (as_of, end_date, seq_len), (total, pos, neg) in sorted(counts.items())
    )


def serialize_buckets(buckets: list[SplitBucket] | None) -> list[list] | None:
    if buckets is None:
        return None
    return [
        [b.as_of_date.isoformat(), b.label_end_date.isoformat(), b.seq_len, b.total, b.positive, b.negative]
        for b in buckets
    ]

