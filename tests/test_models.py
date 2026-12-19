"""Metrics, baselines, the LightGBM forecaster and the promotion gate."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tokyopower import features as F
from tokyopower.models import LGBMForecaster, Naive, interval_metrics, metrics
from tests.test_features import _synthetic

spec = importlib.util.spec_from_file_location("train", Path(__file__).resolve().parents[1] / "scripts" / "train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def test_metrics_values():
    idx = pd.date_range("2026-01-01", periods=48, freq="h")
    y = pd.Series(100.0, index=idx)
    m = metrics(y, y * 1.1)
    assert m["mape"] == pytest.approx(10.0) and m["peak_mape"] == pytest.approx(10.0)
    assert m["bias_mw"] == pytest.approx(10.0)


def test_interval_metrics():
    y = pd.Series([1.0, 5.0, 10.0])
    out = interval_metrics(y, pd.Series([0.0, 0.0, 0.0]), pd.Series([2.0, 6.0, 6.0]))
    assert out["coverage"] == pytest.approx(2 / 3) and out["mean_width_mw"] == pytest.approx(14 / 3)


def test_naive_uses_lag_column():
    X = pd.DataFrame({"lag_168": [1.0, 2.0]})
    assert Naive("lag_168").predict(X).tolist() == [1.0, 2.0]


def test_lgbm_learns_daily_shape_and_brackets_it():
    demand, weather = _synthetic(days=60)
    rows = F.training_rows(F.build_frame(demand, weather))
    train_rows, test_rows = rows.iloc[:-72], rows.iloc[-72:]
    model = LGBMForecaster(params={**LGBMForecaster().params, "n_estimators": 150}).fit(train_rows, train_rows[F.TARGET])
    pred = model.predict(test_rows)
    assert metrics(test_rows[F.TARGET], pd.Series(pred, index=test_rows.index))["mape"] < 3.0
    lo, hi = model.predict_interval(test_rows)
    assert (lo <= pred).all() and (pred <= hi).all()
    assert set(model.importance()) == set(F.FEATURES)


def _summary(lgbm, naive):
    return {"lgbm": {"mape": lgbm}, "naive_week": {"mape": naive}}


def test_gate_passes_good_model():
    ok, _ = train.gate(_summary(2.0, 5.0), {"walk_forward": {"lgbm": {"mape": 2.1}}})
    assert ok


def test_gate_rejects_model_close_to_naive():
    ok, reasons = train.gate(_summary(4.5, 5.0), None)
    assert not ok and "naive" in reasons[0]


def test_gate_rejects_regression():
    ok, reasons = train.gate(_summary(3.0, 6.0), {"walk_forward": {"lgbm": {"mape": 2.0}}})
    assert not ok and any("production" in r for r in reasons)


def test_conformal_calibration_widens_overconfident_band():
    demand, weather = _synthetic(days=200, seed=3)
    rows = F.training_rows(F.build_frame(demand, weather))
    train_rows, test_rows = rows.iloc[:-24 * 14], rows.iloc[-24 * 14:]
    params = {**LGBMForecaster().params, "n_estimators": 120}
    raw = LGBMForecaster(params=params, calibration_days=10_000).fit(train_rows, train_rows[F.TARGET])  # no calibration window
    cal = LGBMForecaster(params=params, calibration_days=40).fit(train_rows, train_rows[F.TARGET])
    assert raw.conformal_ == 0.0
    y = test_rows[F.TARGET]
    cov = lambda m: interval_metrics(y, *map(lambda a: pd.Series(a, index=y.index), m.predict_interval(test_rows)))["coverage"]
    assert cov(cal) >= 0.7
