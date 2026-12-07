import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

import monitor
from config import FEATURES, PREDICTION, TARGET, TRAIN_WINDOW_MONTHS


@pytest.fixture
def small_model(monkeypatch):
    """Swap in a tiny forest so training tests run in seconds."""
    monkeypatch.setattr(monitor, "make_model",
                        lambda: RandomForestRegressor(n_estimators=10, max_depth=8,
                                                      n_jobs=1, random_state=0))


def months_of(df):
    return sorted(df["period"].unique())


def test_no_target_leakage_in_features():
    for col in ["cnt", "casual", "registered", "mnth", "season", "yr", "dteday", "instant"]:
        assert col not in FEATURES


def test_window_is_six_consecutive_months_with_no_future_data(data):
    months = months_of(data)
    for end in [5, 6, 12, len(months) - 1]:
        w = monitor.window_for(data, months, end)
        got = months_of(w)
        assert got == months[end - TRAIN_WINDOW_MONTHS + 1: end + 1]
        assert max(got) == months[end]                  # nothing after the window end


def test_window_at_start_is_clipped(data):
    months = months_of(data)
    assert months_of(monitor.window_for(data, months, 2)) == months[:3]


def test_train_returns_model_baseline_and_reference(data, small_model):
    months = months_of(data)
    window = monitor.window_for(data, months, 5)
    model, base_rmse, reference = monitor.train(window)

    assert list(reference.columns) == FEATURES + [TARGET, PREDICTION]
    assert len(reference) == len(window)
    assert reference[PREDICTION].notna().all()
    assert base_rmse > 0
    assert model.predict(window[FEATURES].head(5)).shape == (5,)


def test_baseline_is_forward_holdout_on_last_month(data, small_model):
    """Baseline = model fit on months 1-5 of the window, scored on month 6."""
    months = months_of(data)
    window = monitor.window_for(data, months, 5)
    _, base_rmse, _ = monitor.train(window)

    last = window["period"] == months[5]
    m = monitor.make_model().fit(window.loc[~last, FEATURES], window.loc[~last, TARGET])
    expected = monitor.rmse(window.loc[last, TARGET], m.predict(window.loc[last, FEATURES]))
    assert base_rmse == pytest.approx(expected)


def test_reference_predictions_are_out_of_fold(data, small_model):
    """Reference predictions must not be the final model's in-sample predictions,
    which would make training-time quality look better than it really is."""
    months = months_of(data)
    window = monitor.window_for(data, months, 5)
    model, _, reference = monitor.train(window)
    in_sample_pred = model.predict(window[FEATURES])
    assert not np.allclose(reference[PREDICTION].to_numpy(), in_sample_pred)
    oof_rmse = monitor.rmse(reference[TARGET], reference[PREDICTION])
    in_sample = monitor.rmse(window[TARGET], in_sample_pred)
    assert oof_rmse > in_sample


def test_training_is_deterministic(data, small_model):
    months = months_of(data)
    window = monitor.window_for(data, months, 5)
    a = monitor.train(window)
    b = monitor.train(window)
    assert a[1] == b[1]
    np.testing.assert_array_equal(a[2][PREDICTION], b[2][PREDICTION])
