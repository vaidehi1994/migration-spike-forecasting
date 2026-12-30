import numpy as np
import pandas as pd
import pytest

import experiments as ex
import pipeline as pl


@pytest.fixture(scope="module")
def raw():
    return pl.simulate(n_origins=4, n_dest=2, seed=1)


def test_features_do_not_use_the_future(raw):
    """Changing flows after a date must not change any feature up to it."""
    cut = pd.Timestamp("2020-06-01")
    changed = raw.copy()
    changed.loc[changed.month > cut, "flow"] *= 10
    a, b = pl.add_features(raw), pl.add_features(changed)
    past = a.month <= cut
    pd.testing.assert_frame_equal(a.loc[past, pl.FEATURES], b.loc[past, pl.FEATURES])


def test_changepoint_flags_a_jump_but_not_a_plateau():
    df = pd.DataFrame({pl.KEY: "A", "month": pd.date_range("2015-01-01", periods=30, freq="MS"),
                       "flow": [100.0, 102.0] * 10 + [500.0] * 10, "conflict": 0.0, "disaster": 0.0,
                       **{c: np.arange(30.0) for c in pl.STRUCT}})
    flagged = np.flatnonzero(pl.add_features(df).cp_up_flag)
    assert flagged.tolist() == [20]


def test_training_targets_end_before_test_period(raw):
    df = pl.add_labels(pl.add_features(raw), h=6)
    assert (df.target_month == df.month + pd.DateOffset(months=6)).all()
    train = df[df.target_month <= pl.TRAIN_END]
    assert train.month.max() == pd.Timestamp("2021-06-01")


def test_current_spike_label_always_has_the_input_flag(raw):
    df = pl.add_labels(pl.add_features(raw), h=1)
    assert (df.loc[df.label_current == 0, "cp_up_flag"] == 1).all()


def test_multiclass_brier():
    y = np.array([0, 1])
    assert pl.multiclass_brier(np.eye(4)[y], y) == 0
    assert pl.multiclass_brier(np.eye(4)[[1, 0]], y) == 2


def test_choose_threshold_maximizes_recall_at_required_precision():
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert ex.choose_threshold(y, p, min_precision=0.75) == 0.6
    assert ex.choose_threshold(y, p, min_precision=1.0) == 0.8


def test_choose_threshold_returns_nan_when_target_is_unreachable():
    assert np.isnan(ex.choose_threshold(np.array([0, 1]), np.array([0.9, 0.1]), 0.9))
