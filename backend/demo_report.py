"""Build a point-in-time report from the demo snapshots."""

from datetime import date

from .demo_data import COMPANIES, FACTOR_NAMES

BASE_SCORE = 20


def warning_level(score):
    if score >= 65:
        return "high"
    if score >= 40:
        return "watch"
    return "low"


def build_demo_report(company_code: str, as_of: date) -> dict | None:
    company = COMPANIES[company_code]
    requested_date = as_of.isoformat()
    history = []
    factors = ()
    for snapshot_date, snapshot_factors in company["snapshots"]:
        if snapshot_date > requested_date:
            break
        factors = snapshot_factors
        score = BASE_SCORE + sum(factors)
        history.append({
            "date": snapshot_date,
            "score": score,
            "level": warning_level(score),
        })

    if not history:
        return None

    latest = history[-1]
    change = latest["score"] - history[-2]["score"] if len(history) > 1 else None
    contributions = [
        {"name": name, "points": points}
        for name, points in zip(FACTOR_NAMES, factors, strict=True)
    ]
    contributions.sort(key=lambda factor: abs(factor["points"]), reverse=True)

    return {
        "mode": "demo",
        "company": {"code": company_code, "name": company["name"], "sector": company["sector"]},
        "as_of": requested_date,
        "snapshot_date": latest["date"],
        "score": latest["score"],
        "level": latest["level"],
        "change": change,
        "base_score": BASE_SCORE,
        "factors": contributions,
        "history": history,
    }
