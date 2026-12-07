"""Evidently wrapper: one HTML report per month plus the numbers the trigger needs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift
from evidently.presets import DataDriftPreset, RegressionPreset

from config import CATEGORICAL, FEATURES, NUMERICAL, PREDICTION, TARGET

DEFINITION = DataDefinition(
    numerical_columns=NUMERICAL + [TARGET, PREDICTION],
    categorical_columns=CATEGORICAL,
    regression=[Regression(target=TARGET, prediction=PREDICTION)],
)


def _dataset(frame: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(frame, data_definition=DEFINITION)


def run_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    """Run drift + regression report, save HTML, return drift share and drifted columns."""
    report = Report([
        DataDriftPreset(columns=FEATURES),
        RegressionPreset(),
        # explicit metrics so we can read their values back reliably
        DriftedColumnsCount(columns=FEATURES),
        *[ValueDrift(column=c) for c in FEATURES],
    ])
    snapshot = report.run(current_data=_dataset(current), reference_data=_dataset(reference))
    snapshot.save_html(str(html_path))

    share, drifted = None, []
    for m in snapshot.dict()["metrics"]:
        cfg = m.get("config", {})
        kind = cfg.get("type", "")
        if kind.endswith("DriftedColumnsCount") and cfg.get("columns") == FEATURES:
            share = float(m["value"]["share"])
        elif kind.endswith("ValueDrift"):
            threshold = cfg.get("threshold")
            p_or_dist = float(m["value"])
            method = cfg.get("method", "") or ""
            # p-value based tests drift when value < threshold; distance tests when >= threshold
            is_p = "p_value" in method.lower()
            if threshold is not None and ((p_or_dist < threshold) if is_p else (p_or_dist >= threshold)):
                drifted.append(cfg["column"])
    if share is None:
        share = len(drifted) / len(FEATURES)
    return {"drift_share": share, "drifted_columns": drifted}
