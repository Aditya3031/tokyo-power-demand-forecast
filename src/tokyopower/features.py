"""Feature engineering for a day-ahead forecast.

Setting: on day D we forecast every hour of day D+1. To stay honest whatever
time of day the forecast is issued, demand is only used up to the end of day
D-1 — so for a target hour t the most recent demand lag is t-48h. Weather for
the target hour is a forecast at issue time (in training: reanalysis, which is
a known optimism and is discussed in the README).
"""
from __future__ import annotations

from datetime import date, timedelta

import jpholiday
import numpy as np
import pandas as pd

COMFORT_COOL_C = 22.0  # above: air conditioning load
COMFORT_HEAT_C = 16.0  # below: heating load

CALENDAR = [
    "hour", "dow", "month", "doy_sin", "doy_cos",
    "is_holiday", "is_offday", "day_type", "is_bridge", "is_obon", "is_year_end", "is_golden_week",
]
WEATHER = [
    "temperature_2m", "relative_humidity_2m", "apparent_temperature", "shortwave_radiation",
    "cloud_cover", "precipitation", "cdh", "hdh", "temp_24h_mean", "temp_day_max", "temp_day_min",
    "temp_change_48h", "radiation_day_sum",
]
LAGS = [
    "lag_48", "lag_72", "lag_168", "lag_336",
    "day2_mean", "day2_max", "day2_min", "week_mean", "lag_48_offday", "lag_168_offday",
]
FEATURES = CALENDAR + WEATHER + LAGS
TARGET = "demand_mw"


# --- Calendar ----------------------------------------------------------------

def is_holiday(d: date) -> bool:
    return jpholiday.is_holiday(d)


def is_offday(d: date) -> bool:
    """Weekend, national holiday or the New-Year / Obon closure periods."""
    return d.weekday() >= 5 or is_holiday(d) or _year_end(d) or _obon(d)


def _year_end(d: date) -> bool:
    return (d.month == 12 and d.day >= 29) or (d.month == 1 and d.day <= 3)


def _obon(d: date) -> bool:
    return d.month == 8 and 13 <= d.day <= 16


def _golden_week(d: date) -> bool:
    return (d.month == 4 and d.day >= 29) or (d.month == 5 and d.day <= 6)


def day_type(d: date) -> int:
    """0 workday, 1 Saturday, 2 Sunday/holiday/closure."""
    if d.weekday() == 6 or is_holiday(d) or _year_end(d):
        return 2
    if d.weekday() == 5:
        return 1
    return 0


def calendar_frame(days: list[date]) -> pd.DataFrame:
    rows = []
    for d in days:
        off = is_offday(d)
        bridge = (not off) and is_offday(d - timedelta(days=1)) and is_offday(d + timedelta(days=1))
        rows.append(
            {
                "date": d,
                "is_holiday": int(is_holiday(d)),
                "is_offday": int(off),
                "day_type": day_type(d),
                "is_bridge": int(bridge),
                "is_obon": int(_obon(d)),
                "is_year_end": int(_year_end(d)),
                "is_golden_week": int(_golden_week(d)),
            }
        )
    return pd.DataFrame(rows)


# --- Frame -------------------------------------------------------------------

def build_frame(demand: pd.DataFrame, weather: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per hour with features and (where known) the target.

    ``until``: extend the hourly index to this timestamp (inclusive) so future
    hours get feature rows with an empty target.
    """
    end = max(demand["timestamp"].max(), until) if until is not None else demand["timestamp"].max()
    index = pd.date_range(demand["timestamp"].min(), end, freq="h", name="timestamp")
    df = pd.DataFrame(index=index)
    df[TARGET] = demand.set_index("timestamp")[TARGET].reindex(index)

    w = weather.set_index("timestamp").reindex(index)
    for col in ["temperature_2m", "relative_humidity_2m", "apparent_temperature",
                "shortwave_radiation", "cloud_cover", "precipitation"]:
        df[col] = w[col].interpolate(limit=3)

    ts = df.index
    df["hour"] = ts.hour
    df["dow"] = ts.dayofweek
    df["month"] = ts.month
    doy = ts.day_of_year.to_numpy()
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    days = sorted({t.date() for t in ts} | {(t - pd.Timedelta(hours=168)).date() for t in ts[:1]})
    cal = calendar_frame(days).set_index("date")
    dates = pd.Index(ts.date)
    for col in ["is_holiday", "is_offday", "day_type", "is_bridge", "is_obon", "is_year_end", "is_golden_week"]:
        df[col] = cal[col].reindex(dates).to_numpy()

    temp = df["temperature_2m"]
    df["cdh"] = (temp - COMFORT_COOL_C).clip(lower=0)
    df["hdh"] = (COMFORT_HEAT_C - temp).clip(lower=0)
    df["temp_24h_mean"] = temp.rolling(24, min_periods=12).mean()  # buildings store heat
    daily_temp = temp.groupby(ts.date)
    df["temp_day_max"] = daily_temp.transform("max").to_numpy()
    df["temp_day_min"] = daily_temp.transform("min").to_numpy()
    df["temp_change_48h"] = temp - temp.shift(48)
    df["radiation_day_sum"] = df["shortwave_radiation"].groupby(ts.date).transform("sum").to_numpy()

    y = df[TARGET]
    for lag in (48, 72, 168, 336):
        df[f"lag_{lag}"] = y.shift(lag)
    daily = y.groupby(ts.date).agg(["mean", "max", "min"])
    daily.index = pd.to_datetime(daily.index)
    # Statistics of day D-1, i.e. two days before the target day.
    day_m2 = pd.DatetimeIndex(ts.normalize() - pd.Timedelta(days=2))
    for stat in ("mean", "max", "min"):
        df[f"day2_{stat}"] = daily[stat].reindex(day_m2).to_numpy()
    week = daily["mean"].rolling(7, min_periods=5).mean()
    df["week_mean"] = week.reindex(day_m2).to_numpy()
    offday = df["is_offday"]
    df["lag_48_offday"] = offday.shift(48)
    df["lag_168_offday"] = offday.shift(168)
    return df


def training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows with a known target and all lag features present."""
    return frame.dropna(subset=[TARGET, "lag_336", "day2_mean", "week_mean", "temperature_2m"])
