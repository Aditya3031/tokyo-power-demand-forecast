"""Calendar rules and the no-leakage guarantee of the day-ahead features."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tokyopower import features as F


def test_calendar_rules():
    assert F.is_holiday(date(2026, 1, 12))          # Coming-of-Age Day
    assert F.day_type(date(2026, 12, 30)) == 2      # year-end closure
    assert F.day_type(date(2026, 12, 19)) == 1      # Saturday
    assert F.day_type(date(2026, 12, 18)) == 0      # Friday
    assert F.is_offday(date(2026, 8, 14))           # Obon
    cal = F.calendar_frame([date(2026, 5, 1)]).iloc[0]
    assert cal["is_golden_week"] == 1


def test_bridge_day():
    # 2026-09-22 (Tue) sits between Respect-for-the-Aged Day (Mon 21st) and the equinox (Wed 23rd).
    cal = F.calendar_frame([date(2026, 9, 22)]).iloc[0]
    assert cal["is_holiday"] == 1 or cal["is_bridge"] == 1


def _synthetic(days=40, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    hour = ts.hour.to_numpy()
    demand = 30000 + 5000 * np.sin(2 * np.pi * (hour - 6) / 24) + rng.normal(0, 300, len(ts))
    temp = 8 + 5 * np.sin(2 * np.pi * (hour - 9) / 24)
    d = pd.DataFrame({"timestamp": ts, "demand_mw": demand})
    w = pd.DataFrame({"timestamp": ts, "temperature_2m": temp, "relative_humidity_2m": 50.0,
                      "apparent_temperature": temp - 2, "shortwave_radiation": 100.0,
                      "cloud_cover": 30.0, "precipitation": 0.0})
    return d, w


@pytest.mark.parametrize("hour", [0, 9, 18, 23])
def test_features_only_use_demand_up_to_end_of_day_before_yesterday(hour):
    """Forecast issued on day D for day D+1: demand is known through day D-1.
    For a target on day T that means nothing after the end of day T-2."""
    demand, weather = _synthetic()
    target = pd.Timestamp("2026-02-01") + pd.Timedelta(hours=hour)
    base = F.build_frame(demand, weather).loc[target, F.FEATURES]
    tampered = demand.copy()
    cutoff = target.normalize() - pd.Timedelta(days=1)  # start of day T-1
    recent = tampered["timestamp"] >= cutoff
    tampered.loc[recent, "demand_mw"] *= 3  # wreck everything inside the forbidden window
    after = F.build_frame(tampered, weather).loc[target, F.FEATURES]
    pd.testing.assert_series_equal(base, after, check_names=False)


def test_day2_stats_are_two_days_before_target():
    demand, weather = _synthetic()
    frame = F.build_frame(demand, weather)
    target = pd.Timestamp("2026-02-01 05:00")
    day = demand[(demand.timestamp >= "2026-01-30") & (demand.timestamp < "2026-01-31")]["demand_mw"]
    assert frame.loc[target, "day2_max"] == pytest.approx(day.max())
    assert frame.loc[target, "lag_48"] == pytest.approx(
        demand.set_index("timestamp").loc[target - pd.Timedelta(hours=48), "demand_mw"])


def test_future_rows_have_features_but_no_target():
    demand, weather = _synthetic()
    end = demand.timestamp.max()
    weather_ext = pd.concat([weather, weather.tail(24).assign(timestamp=lambda d: d.timestamp + pd.Timedelta(days=1))])
    frame = F.build_frame(demand, weather_ext, until=end + pd.Timedelta(hours=24))
    future = frame[frame.index > end]
    assert len(future) == 24
    assert future[F.TARGET].isna().all()
    assert future["lag_48"].notna().all() and future["temperature_2m"].notna().all()
