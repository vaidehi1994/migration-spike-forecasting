"""Two follow-up checks on forecasting NEW spikes (changepoint in the target month).

    python experiments.py

1. Changepoint sensitivity: how do spike counts and skill change with CP_Z?
2. Alert threshold: is a fixed 0.90 better than one chosen on 2021 data?
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import pipeline as pl

HERE = Path(__file__).parent
LABEL = "label_target"
CP_Z_GRID = (2.0, 2.5, 3.0, 3.5)
VALID_START, VALID_END = pd.Timestamp("2021-01-01"), pd.Timestamp("2021-12-01")
MIN_PRECISION = 0.50  # requirement: at least half of alerts are real


def changepoint_sensitivity(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cp_z in CP_Z_GRID:
        df = pl.add_features(raw, cp_z=cp_z)
        for h in pl.HORIZONS:
            r = pl.evaluate(pl.add_labels(df, h), LABEL)
            rows.append({"cp_z": cp_z, "horizon": h, "test_spikes": r["spikes"],
                         "spike_rate": r["spikes"] / r["n_test"], "auroc": r["auroc"],
                         "avg_precision": r["avg_precision"]})
    return pd.DataFrame(rows)


def choose_threshold(y: np.ndarray, p: np.ndarray, min_precision: float) -> float:
    """Threshold with the highest recall among those meeting the precision target."""
    precision, recall, tau = precision_recall_curve(y, p)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        return float("nan")
    best = np.flatnonzero(ok)[np.argmax(recall[:-1][ok])]
    return float(tau[best])


def alert_metrics(y: np.ndarray, p: np.ndarray, tau: float) -> dict:
    alert = p >= tau
    hits = int((alert & y).sum())
    return {"alerts": int(alert.sum()), "true_spikes": int(y.sum()), "hits": hits,
            "precision": hits / alert.sum() if alert.any() else np.nan,
            "recall": hits / y.sum()}


def threshold_comparison(raw: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Fit through 2020, choose the threshold on 2021, evaluate on 2022 onward."""
    df = pl.add_labels(pl.add_features(raw), h)
    train = df[df.target_month < VALID_START]
    valid = df[(df.month >= VALID_START) & (df.target_month <= VALID_END)]
    test = df[df.month > VALID_END]
    model = pl.fit(train, LABEL)
    y_v, p_v = (valid[LABEL] == 0).to_numpy(), model.predict_proba(valid[pl.FEATURES])[:, 0]
    y_t, p_t = (test[LABEL] == 0).to_numpy(), model.predict_proba(test[pl.FEATURES])[:, 0]
    chosen = choose_threshold(y_v, p_v, MIN_PRECISION)
    return pd.DataFrame([
        {"rule": rule, "threshold": tau, "period": period, **alert_metrics(y, p, tau)}
        for rule, tau in (("fixed", pl.TAU), ("chosen on 2021", chosen))
        for period, y, p in (("validation", y_v, p_v), ("test", y_t, p_t))])


def threshold_stability(seeds=range(1, 6)) -> pd.DataFrame:
    """Repeat the threshold comparison on fresh simulated datasets (test period only)."""
    frames = [threshold_comparison(pl.simulate(seed=s)).assign(seed=s) for s in seeds]
    out = pd.concat(frames)
    return out.loc[out.period == "test", ["seed", "rule", "threshold", "precision", "recall"]]


def main():
    raw = pl.simulate()
    for name, result in (("changepoint_sensitivity", changepoint_sensitivity(raw)),
                         ("alert_threshold", threshold_comparison(raw)),
                         ("threshold_stability", threshold_stability())):
        result = result.round(3)
        result.to_csv(HERE / f"results_{name}.csv", index=False)
        print(f"\n{name}\n{result.to_string(index=False)}")


if __name__ == "__main__":
    main()
