"""Shared settings for the drift-monitoring lab."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "hour.csv"
REPORTS_DIR = ROOT / "reports"
MLFLOW_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
EXPERIMENT = "bike-demand-drift-monitoring"
REGISTERED_MODEL = "bike-demand-model"

TARGET = "cnt"
PREDICTION = "prediction"

# Features the model sees and Evidently monitors.
# Left out on purpose:
#   casual, registered -> they add up to cnt (target leakage)
#   mnth, season, yr   -> calendar ids; a month never seen in training would
#                         "drift" every time, which tells us nothing.
NUMERICAL = ["temp", "atemp", "hum", "windspeed", "hr"]
CATEGORICAL = ["holiday", "weekday", "workingday", "weathersit"]
FEATURES = NUMERICAL + CATEGORICAL

# The first model trains on 2011-01 .. 2011-06; every retrain uses the
# most recent TRAIN_WINDOW_MONTHS months (sliding window).
TRAIN_WINDOW_MONTHS = 6

# Retrain when either rule fires.
DRIFT_SHARE_THRESHOLD = 0.5   # share of monitored columns Evidently flags as drifted
RMSE_DEGRADATION = 0.20       # RMSE more than 20% above the model's forward-holdout RMSE

RANDOM_STATE = 42
