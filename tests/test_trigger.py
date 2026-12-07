import pytest

from monitor import decide_retrain

# thresholds used in the lab: drift share >= 0.5, RMSE more than 20% above baseline
T = dict(drift_threshold=0.5, rmse_degradation=0.2)


@pytest.mark.parametrize("drift_share, month_rmse, expected", [
    (0.44, 50.0, (False, "none")),                      # normal month
    (0.56, 45.1, (True, "data_drift")),                 # inputs changed, accuracy fine
    (0.44, 74.3, (True, "performance")),                # concept drift (2012-02 case)
    (0.56, 95.6, (True, "data_drift+performance")),     # both
])
def test_trigger_reasons(drift_share, month_rmse, expected):
    assert decide_retrain(drift_share, month_rmse, 50.0, **T) == expected


def test_drift_threshold_is_inclusive():
    assert decide_retrain(0.5, 50.0, 50.0, **T) == (True, "data_drift")


def test_rmse_threshold_is_strict():
    # exactly +20% does not fire, just above does
    assert decide_retrain(0.0, 60.0, 50.0, **T)[0] is False
    assert decide_retrain(0.0, 60.01, 50.0, **T) == (True, "performance")


def test_better_than_baseline_never_fires_performance():
    assert decide_retrain(0.0, 10.0, 50.0, **T) == (False, "none")
