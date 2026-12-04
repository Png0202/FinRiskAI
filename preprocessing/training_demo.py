"""Reproducible synthetic monthly data for a smoke test of the training pipeline."""

import math
import random
from datetime import date, timedelta

from .sequences import Observation

DEMO_FEATURES = ["debt_to_assets", "current_ratio", "operating_margin"]
DEMO_DATES = (date(2023, 4, 1), date(2024, 4, 1), date(2025, 3, 31))


def make_demo_observations(seed: int) -> list[Observation]:
    random_source = random.Random(seed)
    rows = []
    for company in range(24):
        offset = random_source.uniform(-1.2, 1.2)
        pressure = offset
        for month in range(36):
            as_of = date(2022 + month // 12, 1 + month % 12, 1)
            pressure = (
                0.65 * pressure + 0.35 * offset
                + 0.25 * math.sin(month / 3) + random_source.gauss(0, 0.3)
            )
            features = (
                0.55 + 0.13 * pressure + random_source.gauss(0, 0.04),
                1.5 - 0.33 * pressure + random_source.gauss(0, 0.08),
                0.1 - 0.06 * pressure + random_source.gauss(0, 0.025),
            )
            event_rate = 1 / (1 + math.exp(1.2 - 2.8 * pressure))
            rows.append(Observation(
                f"DEMO-{company + 1:02d}", as_of, features,
                int(random_source.random() < event_rate), as_of + timedelta(days=90),
            ))
    return rows
