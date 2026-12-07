import pytest

from validation import DataValidationError, validate_frame, validate_thresholds


def test_real_dataset_passes(raw):
    assert len(validate_frame(raw.copy())) == 17379


def test_missing_column_is_rejected(raw):
    with pytest.raises(DataValidationError, match="missing columns.*temp"):
        validate_frame(raw.drop(columns=["temp"]))


def test_out_of_range_values_are_rejected(raw):
    bad = raw.copy()
    bad.loc[:9, "temp"] = 1.5          # normalised temperature must be 0..1
    bad.loc[:4, "hr"] = 24             # hours are 0..23
    with pytest.raises(DataValidationError) as e:
        validate_frame(bad)
    assert "temp: 10 values outside" in str(e.value)
    assert "hr: 5 values outside" in str(e.value)


def test_negative_target_is_rejected(raw):
    bad = raw.copy()
    bad.loc[0, "cnt"] = -1
    with pytest.raises(DataValidationError, match="cnt"):
        validate_frame(bad)


def test_nulls_are_rejected(raw):
    bad = raw.copy()
    bad.loc[3, "hum"] = None
    with pytest.raises(DataValidationError, match="null values"):
        validate_frame(bad)


@pytest.mark.parametrize("drift, rmse", [(0, 0.2), (1.2, 0.2), (0.5, 0), (0.5, -0.1)])
def test_bad_thresholds_are_rejected(drift, rmse):
    with pytest.raises(ValueError):
        validate_thresholds(drift, rmse)


def test_default_thresholds_are_valid():
    validate_thresholds(0.5, 0.2)
