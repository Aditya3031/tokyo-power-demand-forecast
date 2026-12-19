"""Hourly Tokyo weather from Open-Meteo (free, no key).

History comes from the ERA5-based archive API (a few days behind real time);
the recent past and the next two days come from the forecast API. Demand in
the TEPCO area is driven mostly by temperature (air conditioning in summer,
heating in winter); humidity and sunshine matter too — rooftop solar is
"behind the meter", so a sunny day lowers the demand the grid sees.

Tokyo (Chiyoda) is used as the single representative point for the area.
"""
from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

LAT, LON = 35.69, 139.69
VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"


def _get(url: str, params: dict, attempts: int = 5) -> dict:
    for attempt in range(attempts):
        try:
            res = requests.get(url, params=params, timeout=60)
            if res.status_code == 429 or res.status_code >= 500:
                raise requests.HTTPError(f"HTTP {res.status_code}")
            res.raise_for_status()
            return res.json()
        except requests.RequestException as exc:
            if attempt == attempts - 1:
                raise
            delay = 3 * 2**attempt
            logger.warning("open-meteo retry in %ss: %s", delay, exc)
            time.sleep(delay)
    raise RuntimeError("unreachable")


def _frame(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame(hourly)
    df["timestamp"] = pd.to_datetime(df.pop("time"))
    return df[["timestamp", *VARIABLES]]


def fetch_archive(start: date, end: date) -> pd.DataFrame:
    """Reanalysis weather, inclusive dates, fetched one year at a time."""
    frames = []
    cursor = start
    while cursor <= end:
        chunk_end = min(end, date(cursor.year, 12, 31))
        payload = _get(
            ARCHIVE,
            {
                "latitude": LAT, "longitude": LON, "timezone": "Asia/Tokyo",
                "start_date": cursor.isoformat(), "end_date": chunk_end.isoformat(),
                "hourly": ",".join(VARIABLES),
            },
        )
        frames.append(_frame(payload))
        cursor = chunk_end + timedelta(days=1)
    return pd.concat(frames, ignore_index=True)


def fetch_recent(past_days: int = 14, forecast_days: int = 3) -> pd.DataFrame:
    """Recent days plus the forecast for the coming days."""
    payload = _get(
        FORECAST,
        {
            "latitude": LAT, "longitude": LON, "timezone": "Asia/Tokyo",
            "past_days": past_days, "forecast_days": forecast_days,
            "hourly": ",".join(VARIABLES),
        },
    )
    return _frame(payload)


def load_weather(path: Path, start: date, today: date | None = None) -> pd.DataFrame:
    """Archive history (cached in ``path``) merged with recent + forecast.

    Forecast values only fill hours the archive does not cover yet.
    """
    today = today or date.today()
    cached = pd.read_csv(path, parse_dates=["timestamp"]) if path.is_file() else pd.DataFrame()
    archive_end = today - timedelta(days=6)  # archive lags real time by ~5 days
    if cached.empty:
        history = fetch_archive(start, archive_end)
    else:
        last = cached["timestamp"].max().date()
        # Re-fetch the last week too: early archive values get revised.
        refetch_from = max(start, last - timedelta(days=7))
        fresh = fetch_archive(refetch_from, archive_end) if refetch_from <= archive_end else pd.DataFrame()
        history = pd.concat([cached[cached["timestamp"].dt.date < refetch_from], fresh], ignore_index=True)
    history = history.dropna(subset=["temperature_2m"]).drop_duplicates("timestamp", keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    history.sort_values("timestamp").to_csv(path, index=False, float_format="%.2f")

    recent = fetch_recent()
    merged = pd.concat([history.assign(_p=0), recent.assign(_p=1)], ignore_index=True)
    merged = merged.sort_values(["timestamp", "_p"]).drop_duplicates("timestamp", keep="first")
    return merged.drop(columns="_p").sort_values("timestamp").reset_index(drop=True)


PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"


def fetch_day_ahead_archive(start: date, end: date) -> pd.DataFrame:
    """Archived weather *forecasts* as issued one day before each hour.

    This is what the day-ahead model would really have seen, so backtests
    that use it are honest about weather-forecast error (observed weather
    flatters any weather-driven model).
    """
    frames = []
    cursor = start
    names = [f"{v}_previous_day1" for v in VARIABLES]
    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=180))
        payload = _get(
            PREVIOUS_RUNS,
            {
                "latitude": LAT, "longitude": LON, "timezone": "Asia/Tokyo",
                "start_date": cursor.isoformat(), "end_date": chunk_end.isoformat(),
                "hourly": ",".join(names),
            },
        )
        df = pd.DataFrame(payload["hourly"])
        df["timestamp"] = pd.to_datetime(df.pop("time"))
        frames.append(df.rename(columns=dict(zip(names, VARIABLES)))[["timestamp", *VARIABLES]])
        cursor = chunk_end + timedelta(days=1)
    return pd.concat(frames, ignore_index=True).dropna(subset=["temperature_2m"])


def load_day_ahead_archive(path: Path, start: date, today: date | None = None) -> pd.DataFrame:
    """Cached day-ahead forecast archive, topped up to yesterday."""
    today = today or date.today()
    cached = pd.read_csv(path, parse_dates=["timestamp"]) if path.is_file() else pd.DataFrame()
    first = start if cached.empty else cached["timestamp"].max().date() + timedelta(days=1)
    if first <= today - timedelta(days=1):
        fresh = fetch_day_ahead_archive(first, today - timedelta(days=1))
        cached = pd.concat([cached, fresh], ignore_index=True).drop_duplicates("timestamp", keep="last")
        path.parent.mkdir(parents=True, exist_ok=True)
        cached.sort_values("timestamp").to_csv(path, index=False, float_format="%.2f")
    return cached
