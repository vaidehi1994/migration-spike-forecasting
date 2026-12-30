"""Forecast migration spikes on synthetic origin-destination corridors.

    python pipeline.py

It builds past-only features, a changepoint flag, and four-class labels, then
trains a boosted tree model and compares two definitions of "Spike":

  current - changepoint in month t, when the forecast is made
  target  - changepoint in month t+h, the month being forecast
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

TRAIN_END = pd.Timestamp("2021-12-01")
HORIZONS = (1, 3, 6)
ROLL, CP_MIN_HIST, CP_Z, CP_RATIO, HIGH_Q, TAU, EPS = 12, 12, 3.0, 1.5, 0.75, 0.90, 1e-5
KEY = "corridor"
STRUCT = [f"struct_{i}" for i in range(12)]
PCS = [f"pc_{i}" for i in range(4)]
FEATURES = ["conflict", "disaster", "flow_lag1", "flow_lag2", "flow_lag3", "flow_lag6",
            "roll_mean_12", "roll_std_12", "z12_lag1", "mom_change_1", "mom_ratio_1",
            "sin_moy", "cos_moy", "cp_up_flag", *PCS]


def simulate(n_origins: int = 30, n_dest: int = 6, seed: int = 42) -> pd.DataFrame:
    """Monthly flows, 2015-2023. Shocks at the origin raise flows for a few months."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2015-01-01", "2023-12-01", freq="MS")
    n = len(months)
    frames = []
    for o in range(n_origins):
        conflict = rng.binomial(1, 0.03, n) * rng.gamma(4, 1, n)
        disaster = rng.binomial(1, 0.03, n) * rng.gamma(3, 1, n)
        shock = conflict + 0.6 * disaster
        push = sum(w * np.concatenate([np.zeros(k), shock[: n - k]])
                   for k, w in enumerate([0.08, 0.25, 0.20, 0.12, 0.05]))
        struct = rng.normal(size=len(STRUCT)) + 0.02 * np.arange(n)[:, None]
        for d in range(n_dest):
            noise = np.zeros(n)
            for t in range(1, n):
                noise[t] = 0.6 * noise[t - 1] + rng.normal(0, 0.12)
            season = 0.2 * np.sin(2 * np.pi * (months.month + rng.integers(12)) / 12)
            log_flow = rng.normal(6, 1) + 0.1 * struct[:, 0] + season + push + noise
            frame = pd.DataFrame(struct, columns=STRUCT)
            frames.append(frame.assign(**{KEY: f"O{o:02d}-D{d}"}, month=months,
                                       flow=rng.poisson(np.exp(log_flow)).astype(float),
                                       conflict=conflict, disaster=disaster))
    return pd.concat(frames, ignore_index=True)


def _past(g, stat: str):
    """Rolling statistic over the previous 12 rows, excluding the current row."""
    return g.transform(lambda s: getattr(s.shift(1).rolling(ROLL, min_periods=1), stat)())


def add_features(df: pd.DataFrame, cp_z: float = CP_Z) -> pd.DataFrame:
    df = df.sort_values([KEY, "month"]).reset_index(drop=True)
    g = df.groupby(KEY)["flow"]
    for k in (1, 2, 3, 6):
        df[f"flow_lag{k}"] = g.shift(k).fillna(0.0)
    mu, sd = _past(g, "mean").fillna(0.0), _past(g, "std").fillna(0.0)
    df["roll_mean_12"], df["roll_std_12"] = mu, sd
    df["z12_lag1"] = (df.flow_lag1 - mu) / (sd + EPS)
    df["mom_change_1"] = df.flow_lag1 - df.flow_lag2
    df["mom_ratio_1"] = (df.flow_lag1 + EPS) / (df.flow_lag2 + EPS)
    angle = 2 * np.pi * df.month.dt.month / 12
    df["sin_moy"], df["cos_moy"] = np.sin(angle), np.cos(angle)
    # Upward changepoint: far above the past year AND a jump on the prior month.
    level = df.flow >= mu + cp_z * (sd + EPS)
    jump = ((df.flow >= CP_RATIO * (df.flow_lag1 + EPS))
            | (df.flow - df.flow_lag1 >= cp_z * (sd + EPS)))
    df["cp_up_flag"] = ((g.cumcount() >= CP_MIN_HIST) & level & jump).astype(float)
    pca = make_pipeline(StandardScaler(), PCA(len(PCS))).fit(df.loc[df.month <= TRAIN_END, STRUCT])
    df[PCS] = pca.transform(df[STRUCT])
    return df


def add_labels(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Labels: 0 Spike, 1 High, 2 Normal, 3 Below."""
    df = df.copy()
    g = df.groupby(KEY)
    df["target_flow"], df["cp_target"] = g["flow"].shift(-h), g["cp_up_flag"].shift(-h)
    df["target_month"] = df.month + pd.DateOffset(months=h)
    df = df.dropna(subset=["target_flow"]).reset_index(drop=True)
    df["lp"] = np.log1p(df.target_flow)
    lp = df.groupby(KEY)["lp"]
    df["z"] = (df.lp - _past(lp, "mean")) / (_past(lp, "std") + EPS)
    z = df.groupby(KEY)["z"]

    def past_q(q):
        return z.transform(lambda s: s.shift(1).rolling(ROLL, min_periods=1)
                           .quantile(q, interpolation="lower"))
    lo, hi = past_q(0.005), past_q(0.995)
    capped = df.z.mask(df.z < lo, lo).mask(df.z > hi, hi)
    df["z"] = capped
    df["z_th"] = df.groupby(KEY)["z"].transform(
        lambda s: s.shift(1).rolling(ROLL, min_periods=1).quantile(HIGH_Q, interpolation="lower"))
    train = df.target_month <= TRAIN_END
    fallback = df.loc[train, "z"].quantile(HIGH_Q)
    enough = df.groupby(KEY).cumcount() >= CP_MIN_HIST
    high = df.z.fillna(0.0) >= df.z_th.where(enough, fallback).fillna(fallback)
    rest = np.where(high, 1, np.where(df.target_flow >= df.flow_lag1, 2, 3))
    df["label_current"] = np.where(high & (df.cp_up_flag == 1), 0, rest)
    df["label_target"] = np.where(high & (df.cp_target == 1), 0, rest)
    return df


def multiclass_brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())


def fit(train: pd.DataFrame, label: str) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
                                           random_state=42)
    model.fit(train[FEATURES], train[label],
              sample_weight=compute_sample_weight("balanced", train[label]))
    return model


def evaluate(df: pd.DataFrame, label: str) -> dict:
    train, test = df[df.target_month <= TRAIN_END], df[df.month > TRAIN_END]
    model = fit(train, label)
    p, y = model.predict_proba(test[FEATURES]), test[label].to_numpy()
    spike, flag = y == 0, test.cp_up_flag.to_numpy() == 1
    called = p[:, 0] >= TAU
    base = np.bincount(train[label], minlength=4) / len(train)
    return {
        "n_test": len(test), "spikes": int(spike.sum()),
        "auroc": roc_auc_score(spike, p[:, 0]),
        "avg_precision": average_precision_score(spike, p[:, 0]),
        "precision_tau90": spike[called].mean() if called.any() else np.nan,
        "recall_tau90": called[spike].mean(),
        "flag_only_precision": spike[flag].mean(),
        "flag_only_recall": flag[spike].mean(),
        "brier": multiclass_brier(p, y),
        "brier_base_rates": multiclass_brier(np.tile(base, (len(y), 1)), y),
    }


def main():
    df = add_features(simulate())
    rows = []
    for h in HORIZONS:
        labeled = add_labels(df, h)
        for definition in ("current", "target"):
            rows.append({"horizon": h, "spike_definition": definition,
                         **evaluate(labeled, f"label_{definition}")})
    out = pd.DataFrame(rows).round(3)
    path = Path(__file__).with_name("results_spike_definition.csv")
    out.to_csv(path, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
