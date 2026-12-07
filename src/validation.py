"""Input validation: the data schema and value ranges, and the trigger thresholds.

The monitor fails fast with a clear message instead of training on bad data.
Ranges come from the UCI Bike Sharing Readme (temp/atemp/hum/windspeed are
already normalised to 0..1).
"""
from __future__ import annotations

import pandas as pd

from config import FEATURES, TARGET

RANGES = {
    "temp": (0.0, 1.0), "atemp": (0.0, 1.0), "hum": (0.0, 1.0), "windspeed": (0.0, 1.0),
    "hr": (0, 23), "holiday": (0, 1), "weekday": (0, 6), "workingday": (0, 1),
    "weathersit": (1, 4), TARGET: (0, None),
}
REQUIRED = ["dteday", *FEATURES, TARGET]


class DataValidationError(ValueError):
    """Raised when the input data does not match the expected schema or ranges."""


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    if df.empty:
        raise DataValidationError("dataset is empty")

    nulls = df[REQUIRED].isna().sum()
    if nulls.any():
        raise DataValidationError(f"null values in: {nulls[nulls > 0].to_dict()}")

    problems = []
    for col, (lo, hi) in RANGES.items():
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            problems.append(f"{col}: not numeric")
            continue
        bad = (s < lo) | ((s > hi) if hi is not None else False)
        if bad.any():
            problems.append(f"{col}: {int(bad.sum())} values outside [{lo}, {hi if hi is not None else 'inf'}]")
    if problems:
        raise DataValidationError("; ".join(problems))
    return df


def validate_thresholds(drift_threshold: float, rmse_degradation: float) -> None:
    if not 0.0 < drift_threshold <= 1.0:
        raise ValueError(f"drift threshold must be in (0, 1], got {drift_threshold}")
    if not 0.0 < rmse_degradation <= 5.0:
        raise ValueError(f"rmse degradation must be in (0, 5], got {rmse_degradation}")
