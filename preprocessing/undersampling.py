"""Train-only sampling of complete labeled windows."""

import random


def class_counts(windows):
    labels = [window.target.label for window in windows]
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Windows must have binary labels.")
    return {"positive": labels.count(1), "negative": labels.count(0), "total": len(labels)}


def undersample_train(windows, negative_ratio=5, seed=42):
    """Sample whole train windows after splitting; preserve positives and order."""
    if type(negative_ratio) is not int or negative_ratio not in (1, 3, 5, 10):
        raise ValueError("negative_ratio must be one of 1, 3, 5, 10")
    before = class_counts(windows)
    if not before["positive"] or not before["negative"]:
        raise ValueError("Training windows must contain both classes.")
    negatives = [i for i, w in enumerate(windows) if w.target.label == 0]
    limit = min(len(negatives), negative_ratio * before["positive"])
    chosen = set(random.Random(seed).sample(negatives, limit))
    sampled = [w for i, w in enumerate(windows) if w.target.label == 1 or i in chosen]
    stats = {"seed": seed, "negative_per_positive": negative_ratio,
             "before": before, "after": class_counts(sampled)}
    return sampled, stats
