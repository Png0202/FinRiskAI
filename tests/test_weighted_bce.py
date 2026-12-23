from datetime import date, timedelta
import math
from unittest import TestCase

import torch
from torch import nn

from models.baselines.training import (
    TrainingConfig,
    build_loss_fn,
    compute_pos_weight,
    train_model,
)
from preprocessing.sequences import Observation, Window


def make_window(
    company_id: str,
    as_of: date,
    label: int | None,
    feature_base: float = 0.0,
    window_size: int = 3,
) -> Window:
    history = []
    for step in range(window_size):
        step_date = as_of - timedelta(days=30 * (window_size - 1 - step))
        is_target = step == window_size - 1
        obs_label = label if is_target else None
        label_end = as_of + timedelta(days=365) if (is_target and label is not None) else None
        history.append(
            Observation(
                company_id=company_id,
                as_of_date=step_date,
                features=(feature_base + 0.1 * step, 1.0 - 0.05 * step),
                label=obs_label,
                label_end_date=label_end,
            )
        )
    return Window(target=history[-1], history=tuple(history))


def make_split(n_negative: int, n_positive: int, start_year: int) -> list[Window]:
    windows = []
    for idx in range(n_negative):
        windows.append(
            make_window(
                f"NEG-{start_year}-{idx}",
                date(start_year, 1, 1) + timedelta(days=idx),
                label=0,
                feature_base=-0.5 - 0.01 * idx,
            )
        )
    for idx in range(n_positive):
        windows.append(
            make_window(
                f"POS-{start_year}-{idx}",
                date(start_year, 6, 1) + timedelta(days=idx),
                label=1,
                feature_base=0.5 + 0.01 * idx,
            )
        )
    return windows


class WeightedBCELossTest(TestCase):
    def test_training_config_defaults_weighted_bce_off(self):
        config = TrainingConfig(epochs=2, patience=2, batch_size=8, hidden_size=8, seed=42)
        self.assertFalse(config.weighted_bce)

    def test_compute_pos_weight_returns_negative_to_positive_ratio(self):
        imbalanced = make_split(n_negative=9, n_positive=1, start_year=2020)
        self.assertAlmostEqual(compute_pos_weight(imbalanced), 9.0, places=6)

        undersampled = make_split(n_negative=3, n_positive=2, start_year=2020)
        self.assertAlmostEqual(compute_pos_weight(undersampled), 1.5, places=6)

    def test_compute_pos_weight_requires_both_binary_classes(self):
        cases = (
            ("empty", []),
            ("only_negative", make_split(n_negative=4, n_positive=0, start_year=2020)),
            ("only_positive", make_split(n_negative=0, n_positive=4, start_year=2020)),
            ("missing_label", [make_window("NONE-1", date(2020, 1, 1), label=None)]),
        )
        for name, windows in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    compute_pos_weight(windows)

    def test_build_loss_fn_default_off_returns_unweighted_bce_with_logits(self):
        train_windows = make_split(n_negative=8, n_positive=2, start_year=2020)
        loss_fn, pos_weight = build_loss_fn(train_windows, weighted_bce=False, device="cpu")
        self.assertIsInstance(loss_fn, nn.BCEWithLogitsLoss)
        self.assertIsNone(loss_fn.pos_weight)
        self.assertIsNone(pos_weight)

    def test_build_loss_fn_weighted_applies_pos_weight_directly_to_logits(self):
        train_windows = make_split(n_negative=8, n_positive=2, start_year=2020)
        loss_fn, pos_weight = build_loss_fn(train_windows, weighted_bce=True, device="cpu")
        self.assertIsInstance(loss_fn, nn.BCEWithLogitsLoss)
        self.assertAlmostEqual(pos_weight, 4.0, places=6)
        self.assertIsNotNone(loss_fn.pos_weight)
        self.assertAlmostEqual(float(loss_fn.pos_weight.item()), 4.0, places=6)

        logits = torch.tensor([-1.5, 0.7], dtype=torch.float32)
        targets = torch.tensor([1.0, 0.0], dtype=torch.float32)
        actual = float(loss_fn(logits, targets).item())

        # Direct logit formula: -(pos_weight * y * log(sigmoid(z)) + (1 - y) * log(1 - sigmoid(z)))
        p0 = 1.0 / (1.0 + math.exp(1.5))
        p1 = 1.0 / (1.0 + math.exp(-0.7))
        expected = 0.5 * (-4.0 * math.log(p0) - math.log(1.0 - p1))
        self.assertAlmostEqual(actual, expected, places=5)

    def test_train_model_default_off_leaves_pos_weight_none(self):
        splits = {
            "train": make_split(n_negative=8, n_positive=2, start_year=2020),
            "validation": make_split(n_negative=4, n_positive=2, start_year=2021),
        }
        config = TrainingConfig(epochs=2, patience=2, batch_size=4, hidden_size=8, seed=7)
        result = train_model(splits, config)
        self.assertIsNone(result["pos_weight"])

    def test_train_model_weighted_bce_uses_passed_train_split_only_and_changes_loss(self):
        # Train is 10:2 (pos_weight=5.0), validation is 2:6 (ratio 1/3) to verify no validation leakage.
        splits = {
            "train": make_split(n_negative=10, n_positive=2, start_year=2020),
            "validation": make_split(n_negative=2, n_positive=6, start_year=2021),
        }
        unweighted_cfg = TrainingConfig(
            epochs=3, patience=3, batch_size=6, hidden_size=8, seed=11, weighted_bce=False
        )
        weighted_cfg = TrainingConfig(
            epochs=3, patience=3, batch_size=6, hidden_size=8, seed=11, weighted_bce=True
        )
        unweighted = train_model(splits, unweighted_cfg)
        weighted = train_model(splits, weighted_cfg)

        self.assertIsNone(unweighted["pos_weight"])
        self.assertAlmostEqual(weighted["pos_weight"], 5.0, places=6)
        self.assertNotAlmostEqual(
            unweighted["history"][0]["loss"],
            weighted["history"][0]["loss"],
            places=4,
        )

    def test_train_model_weighted_bce_reflects_post_undersampling_train_split(self):
        # Simulate caller passing an undersampled train split (4:2 -> pos_weight=2.0).
        undersampled_train = make_split(n_negative=4, n_positive=2, start_year=2020)
        validation = make_split(n_negative=10, n_positive=2, start_year=2021)
        config = TrainingConfig(
            epochs=2, patience=2, batch_size=4, hidden_size=8, seed=13, weighted_bce=True
        )
        result = train_model({"train": undersampled_train, "validation": validation}, config)
        self.assertAlmostEqual(result["pos_weight"], 2.0, places=6)
