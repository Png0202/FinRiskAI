from datetime import date
import math
from unittest import TestCase

from evaluation.temporal import (
    SplitBucket,
    resolve_split_from_buckets,
    resolve_temporal_split_by_ratios,
    split_windows,
    validate_split_ratios,
    windows_to_buckets,
)
from preprocessing.sequences import Observation, build_windows


def make_annual_observations(years_and_labels: list[tuple[str, int, int]]) -> list[Observation]:
    rows = []
    for company_id, year, label in years_and_labels:
        rows.append(
            Observation(
                company_id=company_id,
                as_of_date=date(year, 12, 31),
                features=(1.0, 2.0),
                label=label,
                label_end_date=date(year + 1, 12, 31),
            )
        )
    return rows


class TemporalRatioSplitsTest(TestCase):
    def test_validate_split_ratios_enforces_bounds_and_sum_100(self):
        self.assertEqual(validate_split_ratios(60, 20, 20), (60.0, 20.0, 20.0))
        self.assertEqual(validate_split_ratios(33.3, 33.3, 33.4), (33.3, 33.3, 33.4))
        for bad in (
            (70, 20, 20),
            (0, 50, 50),
            (0.5, 49.5, 50),
            (99, 0.5, 0.5),
            (-10, 60, 50),
            (math.nan, 50, 50),
            (math.inf, 50, 50),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_split_ratios(*bad)

    def test_resolve_temporal_split_excludes_boundary_horizons_and_matches_split_windows(self):
        entries = []
        for year in range(2010, 2021):
            for idx in range(4):
                entries.append((f"C{idx}", year, 1 if idx == 0 else 0))
        observations = make_annual_observations(entries)
        windows = build_windows(observations, window_size=2)

        summary = resolve_temporal_split_by_ratios(windows, (60, 20, 20))
        dates = (
            summary["validation_start"],
            summary["test_start"],
            summary["observed_through"],
        )
        splits = split_windows(windows, *dates)

        self.assertLess(dates[0], dates[1])
        self.assertLessEqual(dates[1], dates[2])
        self.assertEqual(summary["total_windows"], len(windows))
        retained = sum(len(part) for part in splits.values())
        self.assertEqual(summary["retained_windows"], retained)
        self.assertEqual(summary["excluded_windows"], len(windows) - retained)
        self.assertGreater(summary["excluded_windows"], 0)

        for name in ("train", "validation", "test"):
            part = splits[name]
            stats = summary["splits"][name]
            self.assertEqual(stats["samples"], len(part))
            self.assertEqual(stats["positive"], sum(1 for w in part if w.target.label == 1))
            self.assertEqual(stats["negative"], sum(1 for w in part if w.target.label == 0))
            self.assertEqual(stats["start_date"], min(w.target.as_of_date for w in part))
            self.assertEqual(stats["end_date"], max(w.target.as_of_date for w in part))
            self.assertAlmostEqual(stats["actual_pct"], 100.0 * len(part) / retained, places=5)

        buckets = windows_to_buckets(observations)
        bucket_summary = resolve_split_from_buckets(buckets, window_size=2, ratios=(60, 20, 20))
        self.assertEqual(bucket_summary, summary)

    def test_resolve_rejects_fewer_than_three_dates_or_unsplitable_horizons(self):
        two_dates = make_annual_observations([("A", 2018, 0), ("A", 2019, 1), ("B", 2018, 1), ("B", 2019, 0)])
        with self.assertRaises(ValueError):
            resolve_temporal_split_by_ratios(build_windows(two_dates, window_size=1), (60, 20, 20))

        overlapping = [
            Observation("A", date(2020, 1, 1), (1.0,), 0, date(2025, 1, 1)),
            Observation("A", date(2020, 2, 1), (1.0,), 1, date(2025, 1, 1)),
            Observation("A", date(2020, 3, 1), (1.0,), 0, date(2025, 1, 1)),
        ]
        with self.assertRaises(ValueError):
            resolve_temporal_split_by_ratios(build_windows(overlapping, window_size=1), (60, 20, 20))

    def test_train_lstm_cli_accepts_split_ratios_and_rejects_conflicting_flags(self):
        import sys
        from unittest.mock import patch
        from scripts.train_lstm import parse_args

        with patch.object(
            sys,
            "argv",
            [
                "train_lstm.py",
                "--csv",
                "sample.csv",
                "--features",
                "x1",
                "--split-ratios",
                "70",
                "15",
                "15",
            ],
        ):
            parsed = parse_args()
            self.assertEqual(tuple(parsed.split_ratios), (70.0, 15.0, 15.0))
            self.assertIsNone(parsed.validation_start)

        for invalid_argv in (
            ["train_lstm.py", "--csv", "sample.csv", "--features", "x1", "--split-ratios", "70", "20", "20"],
            [
                "train_lstm.py",
                "--csv",
                "sample.csv",
                "--features",
                "x1",
                "--split-ratios",
                "70",
                "15",
                "15",
                "--validation-start",
                "2020-01-01",
                "--test-start",
                "2021-01-01",
                "--observed-through",
                "2022-01-01",
            ],
        ):
            with self.subTest(argv=invalid_argv):
                with patch.object(sys, "argv", invalid_argv):
                    with self.assertRaises(SystemExit):
                        parse_args()

    def test_parquet_and_csv_split_buckets_match_observation_windows(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import duckdb
        from backend.dataset_profile import csv_split_buckets, parquet_split_buckets
        from preprocessing.sequences import read_observations

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parquet_path = root / "sample_h2.parquet"
            with duckdb.connect() as conn:
                conn.sql(
                    """
                    SELECT * FROM (VALUES
                        ('F1', 2016, 0, 1.2),
                        ('F1', 2017, 1, 0.8),
                        ('F1', 2018, 0, 1.1),
                        ('F1', 2019, 1, 0.7),
                        ('F1', 2020, 0, 1.0),
                        ('F2', 2016, 1, 0.9),
                        ('F2', 2017, 0, 1.4),
                        ('F2', 2018, 1, 0.6),
                        ('F2', 2019, 0, 1.3),
                        ('F2', 2020, 1, 0.5)
                    ) AS t(emis_id, year, main_label, ratio)
                    """
                ).write_parquet(str(parquet_path))

            p_buckets = parquet_split_buckets(parquet_path, horizon_years=1)
            self.assertIsNotNone(p_buckets)
            p_summary = resolve_split_from_buckets(p_buckets, window_size=1, ratios=(50, 25, 25))
            self.assertEqual(p_summary["total_windows"], 10)

            csv_path = root / "selected.csv"
            csv_path.write_text(
                "\n".join(
                    [
                        "company_id,as_of_date,label,label_end_date,x1",
                        "A,2020-01-31,,,1.0",
                        "A,2020-02-29,0,2020-03-15,1.1",
                        "A,2020-04-30,1,2020-05-15,0.9",
                        "A,2020-06-30,0,2020-07-15,1.2",
                        "B,2020-01-31,,,2.0",
                        "B,2020-02-29,1,2020-03-15,2.1",
                        "B,2020-04-30,0,2020-05-15,1.9",
                        "B,2020-06-30,1,2020-07-15,2.2",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            c_buckets = csv_split_buckets(csv_path)
            obs = read_observations(csv_path, ["x1"])
            self.assertEqual(
                resolve_split_from_buckets(c_buckets, window_size=2, ratios=(34, 33, 33)),
                resolve_temporal_split_by_ratios(build_windows(obs, window_size=2), (34, 33, 33)),
            )
