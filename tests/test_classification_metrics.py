import json
from unittest import TestCase

from evaluation.classification import classification_metrics


class ClassificationMetricsTest(TestCase):
    def test_roc_auc_is_recorded_when_both_classes_present(self):
        labels = [0, 0, 1, 1]
        scores = [0.1, 0.4, 0.35, 0.8]
        metrics = classification_metrics(labels, scores, threshold=0.35)
        self.assertIn("roc_auc", metrics)
        self.assertAlmostEqual(metrics["roc_auc"], 0.75, places=6)
        json.dumps(metrics, allow_nan=False)

    def test_roc_auc_is_none_when_single_class_undefined(self):
        for labels, scores in (
            ([0, 0, 0], [0.1, 0.2, 0.3]),
            ([1, 1, 1], [0.7, 0.8, 0.9]),
        ):
            with self.subTest(labels=labels):
                metrics = classification_metrics(labels, scores, threshold=0.5)
                self.assertIn("roc_auc", metrics)
                self.assertIsNone(metrics["roc_auc"])
                json.dumps(metrics, allow_nan=False)
