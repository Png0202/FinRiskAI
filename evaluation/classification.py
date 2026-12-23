"""Validation threshold selection and binary classification reports."""

import math

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


def select_threshold(labels: list[int], scores: list[float]) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    candidates = zip(precision[:-1], recall[:-1], thresholds, strict=True)
    _, threshold = max(
        (2 * p * r / (p + r) if p + r else 0, float(cutoff))
        for p, r, cutoff in candidates
    )
    return threshold


def classification_metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    predicted = [score >= threshold for score in scores]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0
    )
    roc_auc: float | None = None
    if len(set(labels)) == 2:
        value = float(roc_auc_score(labels, scores))
        if math.isfinite(value):
            roc_auc = value
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": roc_auc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier_score": float(brier_score_loss(labels, scores)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }
