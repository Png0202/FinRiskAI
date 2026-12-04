from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from preprocessing.sequences import Observation, build_windows, read_observations
from evaluation.temporal import split_windows


class TrainingSequencesTest(TestCase):
    def test_window_uses_only_own_company_through_target_date(self):
        earliest = Observation("A", date(2023, 1, 1), (1.0,), None, None)
        target = Observation("A", date(2023, 2, 1), (2.0,), 1, date(2023, 3, 1))
        later = Observation("A", date(2023, 3, 1), (3.0,), None, None)
        other = Observation("B", date(2023, 1, 2), (100.0,), None, None)
        windows = build_windows([later, target, other, earliest], 2)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].target, target)
        self.assertEqual(windows[0].history, (earliest, target))

    def test_split_excludes_label_at_boundary_and_not_yet_observed(self):
        rows = [
            Observation("A", date(2023, 1, 1), (1.0,), 0, date(2023, 1, 31)),
            Observation("A", date(2023, 1, 2), (2.0,), 1, date(2023, 2, 1)),
            Observation("A", date(2023, 2, 1), (3.0,), 0, date(2023, 2, 28)),
            Observation("A", date(2023, 2, 2), (4.0,), 1, date(2023, 3, 1)),
            Observation("A", date(2023, 3, 1), (5.0,), 0, date(2023, 3, 31)),
            Observation("A", date(2023, 3, 2), (6.0,), 1, date(2023, 4, 1)),
        ]
        splits = split_windows(
            build_windows(rows, 1), date(2023, 2, 1), date(2023, 3, 1), date(2023, 3, 31)
        )
        for name, index in (("train", 0), ("validation", 2), ("test", 4)):
            with self.subTest(split=name):
                self.assertEqual([window.target for window in splits[name]], [rows[index]])

    def test_csv_requires_complete_labels_and_finite_features(self):
        header = "company_id,as_of_date,label,label_end_date,feature\n"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "observations.csv"
            path.write_text(header + "A,2023-01-01,,,1.5\n", encoding="utf-8")
            row, = read_observations(path, ["feature"])
            self.assertEqual(row.features, (1.5,))
            self.assertIsNone(row.label)
            for line, message in (
                ("A,2023-01-01,1,,1.5\n", "label_end_date"),
                ("A,2023-01-01,0,2023-02-01,nan\n", "finite"),
            ):
                with self.subTest(line=line):
                    path.write_text(header + line, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        read_observations(path, ["feature"])
