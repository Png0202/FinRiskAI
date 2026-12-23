"""Load V4FinBench Parquet benchmark tasks and metadata without temporal leakage."""

from datetime import date
import math
from pathlib import Path
import re

from preprocessing.sequences import Observation

KAGGLE_DATASET_REF = "sebastiantomczak10/v4-group-corporate-bankruptcy"
DEFAULT_TASK = "h2"  # h2 = offset 1 year ahead ("1 năm trong tương lai")
DEFAULT_DATES = (date(2015, 1, 1), date(2018, 1, 1), date(2021, 12, 31))

TASK_HORIZONS = {
    "h1": (0, "company_years_h1.parquet", "Năm hiện tại (h=0 · company_years_h1.parquet)"),
    "h2": (1, "company_years_h2.parquet", "1 năm trong tương lai (h=1 · company_years_h2.parquet)"),
    "h3": (2, "company_years_h3.parquet", "2 năm trong tương lai (h=2 · company_years_h3.parquet)"),
    "h4": (3, "company_years_h4.parquet", "3 năm trong tương lai (h=3 · company_years_h4.parquet)"),
    "h5": (4, "company_years_h5.parquet", "4 năm trong tương lai (h=4 · company_years_h5.parquet)"),
    "h6": (5, "company_years_h6.parquet", "5 năm trong tương lai (h=5 · company_years_h6.parquet)"),
}

NON_FEATURE_COLUMNS = frozenset({
    "main_label",
    "label",
    "target",
    "emis_id",
    "company_id",
    "id",
    "num",
    "year",
    "country",
    "has_multiple_industries",
    "incorporation_date_1",
    "incorporation_date_2",
    "legal_form",
    "naics_2digit",
    "naics_3digit",
    "number_of_employees",
    "operational_status",
    "primary_naics_encoded",
    "secondary_naics_encoded",
    "sector_1",
    "state",
})


def catalog_features(metadata_dir: Path | None = None) -> list[str]:
    """Extract ordered financial ratio column names (X15–X131) from column_descriptions.md."""
    root = metadata_dir or (Path(__file__).resolve().parents[1] / "data" / "metadata")
    doc = root / "column_descriptions.md"
    if not doc.is_file():
        return []
    seen = set()
    features = []
    for line in doc.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\|\s*X(\d+)\s*\|\s*`([^`]+)`\s*\|", line)
        if not match:
            continue
        index = int(match.group(1))
        name = match.group(2).strip()
        if index >= 15 and name not in NON_FEATURE_COLUMNS and name not in seen:
            seen.add(name)
            features.append(name)
    return features


def resolve_task_parquet(task: str = DEFAULT_TASK, explicit_path: Path | None = None) -> Path:
    if task not in TASK_HORIZONS:
        raise ValueError(f"Unsupported V4FinBench task {task!r}. Choose from {', '.join(TASK_HORIZONS)}.")
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"V4FinBench Parquet file not found: {explicit_path}")
        return explicit_path

    _, filename, _ = TASK_HORIZONS[task]
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        Path("/kaggle/input/v4-group-corporate-bankruptcy") / filename,
        Path("/kaggle/input/datasets/sebastiantomczak10/v4-group-corporate-bankruptcy") / filename,
        repo_root / "data" / "raw" / "v4finbench" / filename,
        repo_root / "data" / "raw" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for match in kaggle_input.rglob(filename):
            if match.is_file():
                return match

    raise FileNotFoundError(
        f"Could not locate {filename}. Attach {KAGGLE_DATASET_REF} on Kaggle or pass --v4-parquet."
    )


def observation_dates(year: int, horizon_years: int) -> tuple[date, date]:
    if horizon_years == 0:
        return date(year, 12, 30), date(year, 12, 31)
    return date(year, 12, 31), date(year + horizon_years, 12, 31)


def read_v4finbench_observations(
    parquet_path: Path,
    task: str = DEFAULT_TASK,
    max_companies: int = 0,
    seed: int = 42,
) -> tuple[list[str], list[Observation]]:
    """Read company-year sequences from a V4FinBench task Parquet file."""
    import pandas as pd

    if task not in TASK_HORIZONS:
        raise ValueError(f"Unsupported V4FinBench task {task!r}.")
    horizon_years, _, _ = TASK_HORIZONS[task]

    frame = pd.read_parquet(parquet_path)
    id_col = next((c for c in ("emis_id", "company_id", "id") if c in frame.columns), None)
    if id_col is None or "year" not in frame.columns or "main_label" not in frame.columns:
        raise ValueError(
            "V4FinBench Parquet requires company identifier ('emis_id'), 'year', and 'main_label' columns."
        )

    feature_cols = [
        col
        for col in frame.columns
        if col not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(frame[col])
    ]
    if not feature_cols:
        raise ValueError("No numeric financial ratio columns found in V4FinBench Parquet.")

    frame = frame[[id_col, "year", "main_label", *feature_cols]].dropna(subset=[id_col, "year", "main_label"])
    if max_companies > 0:
        unique_ids = frame[id_col].drop_duplicates()
        if len(unique_ids) > max_companies:
            sampled_ids = set(unique_ids.sample(n=max_companies, random_state=seed))
            frame = frame[frame[id_col].isin(sampled_ids)]

    # Deduplicate same (company, year) keeping latest entry if any duplicate filing exists
    frame = frame.sort_values([id_col, "year"]).drop_duplicates(subset=[id_col, "year"], keep="last")

    company_values = frame[id_col].astype(str).tolist()
    year_values = frame["year"].astype(int).tolist()
    label_values = frame["main_label"].astype(int).tolist()
    matrix = frame[feature_cols].to_numpy(dtype="float64", copy=True)

    observations: list[Observation] = []
    for idx, (company_id, year, label) in enumerate(zip(company_values, year_values, label_values)):
        if label not in (0, 1):
            continue
        as_of, label_end = observation_dates(year, horizon_years)
        raw_row = matrix[idx]
        cleaned = tuple(float(v) if math.isfinite(float(v)) else math.nan for v in raw_row)
        observations.append(Observation(company_id, as_of, cleaned, label, label_end))

    if not observations:
        raise ValueError("V4FinBench Parquet yielded no labeled company-year observations.")
    return feature_cols, observations
