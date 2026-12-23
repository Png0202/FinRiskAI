from datetime import date
import unittest
from preprocessing.sequences import Observation, Window
from preprocessing.undersampling import class_counts, undersample_train


def make_window(i, label):
    o = Observation(str(i), date(2020, 1, 1), (float(i),), label, date(2020, 2, 1))
    return Window(o, (o,))



def check_ratios_preserve_windows_and_are_reproducible(ratio):
    windows = [make_window(i, int(i < 3)) for i in range(63)]
    original = windows[:]
    sampled, stats = undersample_train(windows, ratio)
    assert stats["before"] == {"positive": 3, "negative": 60, "total": 63}
    assert stats["after"] == {"positive": 3, "negative": 3 * ratio, "total": 3 + 3 * ratio}
    assert all(w in sampled for w in windows[:3])
    assert sampled == [w for w in windows if w in sampled]
    assert all(any(w is original_w for original_w in windows) for w in sampled)
    assert all(w.history == (w.target,) for w in sampled)
    assert windows == original
    assert (sampled, stats) == undersample_train(windows, ratio, seed=42)
    assert stats["seed"] == 42
    assert len({w.target.company_id for w in sampled}) == len(sampled)


def test_insufficient_negatives_are_not_duplicated():
    windows = [make_window(0, 1), make_window(1, 0), make_window(2, 0)]
    sampled, stats = undersample_train(windows)
    assert sampled == windows
    assert stats["negative_per_positive"] == 5


def test_invalid_input_is_rejected():
    windows = [make_window(0, 1), make_window(1, 0)]
    with unittest.TestCase().assertRaises(ValueError):
        undersample_train(windows, 2)
    with unittest.TestCase().assertRaises(ValueError):
        undersample_train(windows[:1])
    with unittest.TestCase().assertRaises(ValueError):
        class_counts([make_window(0, None)])

class UndersamplingTests(unittest.TestCase):
    def test_ratios(self):
        for ratio in (1, 3, 5, 10):
            with self.subTest(ratio=ratio):
                check_ratios_preserve_windows_and_are_reproducible(ratio)
    def test_insufficient(self):
        test_insufficient_negatives_are_not_duplicated()
    def test_invalid(self):
        test_invalid_input_is_rejected()
