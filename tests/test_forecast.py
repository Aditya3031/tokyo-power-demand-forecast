"""The daily job: forecasting today and tomorrow, the append-only log and live scoring."""
import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("forecast", Path(__file__).resolve().parents[1] / "scripts" / "forecast.py")
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)


class FlatModel:
    def predict(self, X):
        return np.full(len(X), 30000.0)

    def predict_interval(self, X):
        return np.full(len(X), 28000.0), np.full(len(X), 32000.0)


def _frame(start="2026-12-18", days=4):
    idx = pd.date_range(start, periods=days * 24, freq="h")
    return pd.DataFrame({"lag_48": 1.0, "week_mean": 1.0, "temperature_2m": 10.0}, index=idx)


def test_forecasts_today_and_tomorrow():
    out = fc.make_forecasts(FlatModel(), _frame(), datetime(2026, 12, 20, 6, 30))
    assert sorted(out["horizon"].unique()) == ["day_ahead", "same_day"]
    assert len(out) == 48
    assert out[out.horizon == "day_ahead"]["timestamp"].min() == pd.Timestamp("2026-12-21")
    assert (out["lo_mw"] <= out["forecast_mw"]).all()


def test_skips_day_with_missing_inputs():
    frame = _frame()
    frame.loc["2026-12-21 05:00", "temperature_2m"] = np.nan
    out = fc.make_forecasts(FlatModel(), frame, datetime(2026, 12, 20, 6, 30))
    assert list(out["horizon"].unique()) == ["same_day"]


def test_log_keeps_first_published_forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "LOG", tmp_path / "log.csv")
    first = pd.DataFrame({"timestamp": [pd.Timestamp("2026-12-21 00:00")], "horizon": ["day_ahead"], "forecast_mw": [100.0]})
    fc.append_log(first)
    again = first.assign(forecast_mw=999.0)
    merged = fc.append_log(again)
    assert merged["forecast_mw"].tolist() == [100.0]


def test_live_scores_head_to_head():
    idx = pd.date_range("2026-12-01", periods=48, freq="h")
    demand = pd.DataFrame({"timestamp": idx, "demand_mw": 100.0})
    log = pd.concat([
        pd.DataFrame({"timestamp": idx, "horizon": "same_day", "forecast_mw": 102.0}),
        pd.DataFrame({"timestamp": idx, "horizon": "day_ahead", "forecast_mw": 104.0}),
    ])
    tepco = pd.DataFrame({"timestamp": idx, "tepco_forecast_mw": 101.0})
    s = fc.live_scores(log, demand, tepco, until=pd.Timestamp("2026-12-03"))
    assert s["same_day"]["mape"] == pytest.approx(2.0)
    assert s["day_ahead"]["mape"] == pytest.approx(4.0)
    assert s["head_to_head"]["tepco_mape"] == pytest.approx(1.0) and s["head_to_head"]["hours"] == 48
