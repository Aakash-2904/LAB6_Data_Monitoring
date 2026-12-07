"""Evidently wrapper: no drift on identical data, drift on data we shift on purpose."""
import pytest

from config import FEATURES, PREDICTION, TARGET
from drift import run_report


@pytest.fixture(scope="module")
def reference(data):
    ref = data[data["period"] < "2011-07"][FEATURES + [TARGET]].copy()
    ref[PREDICTION] = ref[TARGET]
    return ref


def test_identical_data_has_no_drift(reference, tmp_path):
    out = run_report(reference, reference.copy(), tmp_path / "same.html")
    assert out["drift_share"] == 0
    assert out["drifted_columns"] == []
    assert (tmp_path / "same.html").stat().st_size > 10_000      # report was written


def test_injected_shift_is_detected(reference, tmp_path):
    cur = reference.sample(700, random_state=0).copy()
    cur["temp"] = (cur["temp"] + 0.35).clip(upper=1.0)            # a much hotter month
    cur["atemp"] = (cur["atemp"] + 0.35).clip(upper=1.0)
    cur["hum"] = (cur["hum"] - 0.30).clip(lower=0.0)
    cur["windspeed"] = (cur["windspeed"] + 0.25).clip(upper=1.0)
    cur["weathersit"] = 3                                          # all rainy

    out = run_report(reference, cur, tmp_path / "shifted.html")
    assert out["drift_share"] >= 0.5
    assert {"temp", "atemp", "hum", "windspeed", "weathersit"} <= set(out["drifted_columns"])
    # columns we did not touch stay calm
    assert "hr" not in out["drifted_columns"]


def test_drift_share_matches_drifted_columns(reference, tmp_path):
    cur = reference.sample(700, random_state=1).copy()
    cur["temp"] = (cur["temp"] + 0.35).clip(upper=1.0)
    out = run_report(reference, cur, tmp_path / "one.html")
    assert out["drift_share"] == pytest.approx(len(out["drifted_columns"]) / len(FEATURES))
