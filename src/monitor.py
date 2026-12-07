"""Month-by-month drift monitoring with automatic retraining.

Flow
----
1. Train a model on the first TRAIN_WINDOW_MONTHS months.
2. For every following month:
   a. predict the month's demand with the current model
   b. run an Evidently report (data drift + regression quality) against
      the reference data the model was trained on, save it as HTML
   c. retrain on the latest window if drift share or RMSE crosses a threshold
   d. log the check (and any retrain) to MLflow
3. Replay the same months with two other policies, "never retrain" and
   "retrain every month", and plot RMSE over time for all three.
"""
from __future__ import annotations

import argparse
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

from config import (DATA_PATH, DRIFT_SHARE_THRESHOLD, EXPERIMENT, FEATURES,
                    MLFLOW_URI, PREDICTION, RANDOM_STATE, REGISTERED_MODEL,
                    REPORTS_DIR, RMSE_DEGRADATION, TARGET, TRAIN_WINDOW_MONTHS)
from drift import run_report
from validation import validate_frame, validate_thresholds

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------- data / model
def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = validate_frame(pd.read_csv(path, parse_dates=["dteday"]))
    df["period"] = df["dteday"].dt.to_period("M").astype(str)
    return df


def decide_retrain(drift_share: float, month_rmse: float, base_rmse: float,
                   drift_threshold: float, rmse_degradation: float) -> tuple[bool, str]:
    """The trigger. Returns (retrain?, reason)."""
    drift_fire = drift_share >= drift_threshold
    perf_fire = month_rmse / base_rmse - 1 > rmse_degradation
    reason = "+".join(r for r, f in [("data_drift", drift_fire),
                                     ("performance", perf_fire)] if f) or "none"
    return drift_fire or perf_fire, reason


def make_model() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=2,
                                 n_jobs=1, random_state=RANDOM_STATE)


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def train(window: pd.DataFrame):
    """Fit on the window. Returns model, baseline RMSE and the reference frame.

    Baseline RMSE is a *forward* holdout: fit on all but the window's last
    month, score on that last month. That is the same task the monitor faces
    (predict a month the model has not seen). A shuffled K-fold baseline mixes
    days from every month, is always optimistic, and made the trigger fire
    every month (see results/v2_cv_baseline).

    The reference frame carries out-of-fold predictions so Evidently's
    regression section compares against honest (not in-sample) quality.
    """
    X, y = window[FEATURES], window[TARGET]
    last = window["period"] == window["period"].max()
    forward = make_model().fit(X[~last], y[~last])
    base_rmse = rmse(y[last], forward.predict(X[last]))

    oof = cross_val_predict(make_model(), X, y,
                            cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    model = make_model().fit(X, y)
    reference = window[FEATURES + [TARGET]].copy()
    reference[PREDICTION] = oof
    return model, base_rmse, reference


def window_for(df: pd.DataFrame, months: list[str], end_idx: int) -> pd.DataFrame:
    """The TRAIN_WINDOW_MONTHS months ending at months[end_idx] (inclusive)."""
    picked = months[max(0, end_idx - TRAIN_WINDOW_MONTHS + 1): end_idx + 1]
    return df[df["period"].isin(picked)]


# --------------------------------------------------------------------- policies
def replay(df, months, policy: str) -> list[float]:
    """RMSE per monitored month for 'never' or 'monthly' retraining (no Evidently)."""
    start = TRAIN_WINDOW_MONTHS
    model = make_model().fit(*_xy(window_for(df, months, start - 1)))
    out = []
    for i in range(start, len(months)):
        cur = df[df["period"] == months[i]]
        out.append(rmse(cur[TARGET], model.predict(cur[FEATURES])))
        if policy == "monthly":
            model = make_model().fit(*_xy(window_for(df, months, i)))
    return out


def _xy(frame):
    return frame[FEATURES], frame[TARGET]


def log_training(model, window, baseline_rmse, reason, months_used):
    with mlflow.start_run(run_name=f"train_{months_used[-1]}", nested=True):
        mlflow.set_tags({"stage": "train", "reason": reason})
        mlflow.log_params({"window_start": months_used[0], "window_end": months_used[-1],
                           "rows": len(window), "features": ",".join(FEATURES),
                           "n_estimators": 150, "max_depth": 14})
        mlflow.log_metric("baseline_rmse_forward", baseline_rmse)
        sample = window[FEATURES].head(50)
        mlflow.sklearn.log_model(model, name="model", registered_model_name=REGISTERED_MODEL,
                                 signature=infer_signature(sample, model.predict(sample)),
                                 input_example=sample.head(3),
                                 # we trained this model ourselves in this script
                                 skops_trusted_types=["sklearn.tree._tree.Tree"])


# ------------------------------------------------------------------------- main
def main(drift_threshold: float, rmse_degradation: float):
    validate_thresholds(drift_threshold, rmse_degradation)
    REPORTS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load_data()
    months = sorted(df["period"].unique())
    start = TRAIN_WINDOW_MONTHS

    history = []
    with mlflow.start_run(run_name="monitoring_loop"):
        mlflow.log_params({"drift_share_threshold": drift_threshold,
                           "rmse_degradation": rmse_degradation,
                           "train_window_months": TRAIN_WINDOW_MONTHS})

        win_months = months[:start]
        window = window_for(df, months, start - 1)
        model, base_rmse, reference = train(window)
        log_training(model, window, base_rmse, "initial", win_months)
        model_version = 1
        print(f"[train] v1 on {win_months[0]}..{win_months[-1]}  baseline_rmse={base_rmse:.1f}")

        for i in range(start, len(months)):
            month = months[i]
            cur = df[df["period"] == month][FEATURES + [TARGET]].copy()
            cur[PREDICTION] = model.predict(cur[FEATURES])

            html = REPORTS_DIR / f"{month}_drift_report.html"
            drift = run_report(reference, cur, html)
            month_rmse = rmse(cur[TARGET], cur[PREDICTION])
            ratio = month_rmse / base_rmse
            retrain, reason = decide_retrain(drift["drift_share"], month_rmse, base_rmse,
                                             drift_threshold, rmse_degradation)

            row = {"month": month, "model_version": model_version,
                   "rmse": round(month_rmse, 2),
                   "mae": round(mean_absolute_error(cur[TARGET], cur[PREDICTION]), 2),
                   "baseline_rmse": round(base_rmse, 2), "rmse_ratio": round(ratio, 3),
                   "drift_share": round(drift["drift_share"], 3),
                   "drifted_columns": ";".join(drift["drifted_columns"]),
                   "retrain": retrain, "reason": reason}
            history.append(row)

            with mlflow.start_run(run_name=f"check_{month}", nested=True):
                mlflow.set_tags({"stage": "monitor", "month": month, "reason": reason})
                mlflow.log_metrics({k: row[k] for k in
                                    ("rmse", "mae", "rmse_ratio", "drift_share")} |
                                   {"retrain": int(retrain), "model_version": model_version})
                mlflow.log_artifact(str(html), artifact_path="evidently")
            mlflow.log_metrics({"monitor_rmse": month_rmse,
                                "monitor_drift_share": drift["drift_share"]}, step=i - start)

            flag = f"RETRAIN ({reason})" if retrain else "ok"
            print(f"[check] {month}  v{model_version}  rmse={month_rmse:6.1f}  "
                  f"x{ratio:4.2f}  drift={drift['drift_share']:.2f}  -> {flag}")

            if retrain and i < len(months) - 1:
                window = window_for(df, months, i)
                win_months = months[max(0, i - TRAIN_WINDOW_MONTHS + 1): i + 1]
                model, base_rmse, reference = train(window)
                model_version += 1
                log_training(model, window, base_rmse, reason, win_months)
                print(f"[train] v{model_version} on {win_months[0]}..{win_months[-1]}  "
                      f"baseline_rmse={base_rmse:.1f}")

        # --- compare policies --------------------------------------------------
        hist = pd.DataFrame(history)
        never, monthly = replay(df, months, "never"), replay(df, months, "monthly")
        hist["rmse_never_retrain"] = np.round(never, 2)
        hist["rmse_monthly_retrain"] = np.round(monthly, 2)
        hist.to_csv(REPORTS_DIR / "monitoring_history.csv", index=False)

        summary = {
            "months_monitored": len(hist),
            "drift_triggered": {"retrains": int(hist["retrain"].iloc[:-1].sum()),
                                "mean_rmse": round(hist["rmse"].mean(), 2)},
            "never_retrain": {"retrains": 0, "mean_rmse": round(float(np.mean(never)), 2)},
            "monthly_retrain": {"retrains": len(hist) - 1,
                                "mean_rmse": round(float(np.mean(monthly)), 2)},
        }
        (REPORTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
        plot(hist, REPORTS_DIR / "rmse_over_time.png")
        mlflow.log_metrics({f"mean_rmse_{k}": v["mean_rmse"] for k, v in summary.items()
                            if isinstance(v, dict)})
        mlflow.log_artifacts(str(REPORTS_DIR), artifact_path="reports")

    print(json.dumps(summary, indent=2))


def plot(hist: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = range(len(hist))
    ax.plot(x, hist["rmse_never_retrain"], "-o", color="#9e9e9e", label="Never retrain")
    ax.plot(x, hist["rmse_monthly_retrain"], "-o", color="#4c78a8", alpha=.7,
            label="Retrain every month")
    ax.plot(x, hist["rmse"], "-o", color="#e45756", lw=2.4, label="Drift-triggered (this lab)")
    for j, r in enumerate(hist.itertuples()):
        if r.retrain and j < len(hist) - 1:
            ax.axvline(j + 0.5, color="#e45756", ls=":", lw=1)
            # y in axes coordinates (0..1) so the label always sits inside the plot
            ax.text(j + 0.45, 0.98, r.reason.replace("_", " "), transform=ax.get_xaxis_transform(),
                    rotation=90, va="top", ha="right", fontsize=7, color="#e45756")
    ax.set_xticks(list(x), hist["month"], rotation=45, ha="right")
    ax.set_ylabel("RMSE (rentals / hour)")
    ax.set_title("Bike demand model: monthly RMSE under three retraining policies\n"
                 "dotted line = retrain after that month's check")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drift-threshold", type=float, default=DRIFT_SHARE_THRESHOLD)
    ap.add_argument("--rmse-degradation", type=float, default=RMSE_DEGRADATION)
    a = ap.parse_args()
    main(a.drift_threshold, a.rmse_degradation)
