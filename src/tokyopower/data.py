"""TEPCO demand data: download, parse and merge into one hourly series.

Three public sources from TEPCO Power Grid (all Shift-JIS CSV, Japan time):

* ``juyo-YYYY.csv``  hourly demand in 万kW, 2016 → July 2025 (the yearly
  archive stopped being updated mid-2025).
* ``eria_jukyu_YYYYMM_03.csv``  monthly "area supply and demand" files in
  30-minute MW averages, Dec 2023 → today, with the generation mix
  (solar, wind, …). ``03`` is the TEPCO (Tokyo) area.
* ``juyo-d1-j.csv``  today's hourly actuals plus TEPCO's own forecast for
  the day. Not archived by TEPCO, so the daily job archives it.

Everything is converted to MW, hourly means, naive Japan-time timestamps
(Japan has no daylight saving time).
"""
from __future__ import annotations

import io
import logging
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE = "https://www.tepco.co.jp/forecast/html/images"
HEADERS = {"User-Agent": "Mozilla/5.0 (tokyo-power-demand research project)"}
FIRST_YEAR = 2016
FIRST_AREA_MONTH = (2023, 12)
MAN_KW_TO_MW = 10.0  # 1 万kW = 10,000 kW = 10 MW


def _download(url: str, attempts: int = 4) -> bytes | None:
    """GET with retries. Returns None on 404 (file not published)."""
    for attempt in range(attempts):
        try:
            res = requests.get(url, headers=HEADERS, timeout=60)
            if res.status_code == 404:
                return None
            res.raise_for_status()
            return res.content
        except requests.RequestException as exc:
            if attempt == attempts - 1:
                raise
            delay = 2 * 2**attempt
            logger.warning("retry %s in %ss: %s", url, delay, exc)
            time.sleep(delay)
    return None


def _decode(raw: bytes) -> str:
    # TEPCO uses Shift-JIS (cp932); a few files contain stray bytes.
    return raw.decode("cp932", errors="replace")


def _timestamp(dates: pd.Series, times: pd.Series) -> pd.Series:
    return pd.to_datetime(dates.str.strip() + " " + times.str.strip(), format="%Y/%m/%d %H:%M")


# --- Parsers (pure; unit-tested) ------------------------------------------------

def parse_yearly(text: str) -> pd.DataFrame:
    """``juyo-YYYY.csv`` → hourly demand_mw."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("DATE,TIME"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = ["date", "time", "demand"]
    df = df.dropna()
    out = pd.DataFrame(
        {"timestamp": _timestamp(df["date"].astype(str), df["time"].astype(str)),
         "demand_mw": df["demand"].astype(float) * MAN_KW_TO_MW}
    )
    return out[out["demand_mw"] > 0].reset_index(drop=True)


def parse_area_month(text: str) -> pd.DataFrame:
    """``eria_jukyu_YYYYMM_03.csv`` (30-min MW) → hourly demand, solar, wind."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("DATE,TIME"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), header=0)
    cols = list(df.columns)
    # Columns by position, robust to header text changes: DATE, TIME, area demand, …
    solar_col = next((c for c in cols if "太陽光" in c and "実績" in c), None)
    wind_col = next((c for c in cols if "風力" in c and "実績" in c), None)
    ts = _timestamp(df[cols[0]].astype(str), df[cols[1]].astype(str))
    half = pd.DataFrame(
        {
            "timestamp": ts.dt.floor("h"),
            "demand_mw": pd.to_numeric(df[cols[2]], errors="coerce"),
            "solar_mw": pd.to_numeric(df[solar_col], errors="coerce") if solar_col else float("nan"),
            "wind_mw": pd.to_numeric(df[wind_col], errors="coerce") if wind_col else float("nan"),
        }
    )
    half = half[half["demand_mw"] > 0]
    hourly = half.groupby("timestamp", as_index=False).mean()
    return hourly


def parse_daily(text: str) -> pd.DataFrame:
    """``juyo-d1-j.csv`` → today's hourly actual (NaN if not yet) and TEPCO forecast, MW."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("DATE,TIME") and "予測" in line)
    block = []
    for line in lines[start + 1 :]:
        if not line.strip() or not line[0].isdigit():
            break
        block.append(line)
    df = pd.read_csv(io.StringIO("\n".join([lines[start]] + block)))
    cols = list(df.columns)
    actual = pd.to_numeric(df[cols[2]], errors="coerce") * MAN_KW_TO_MW
    return pd.DataFrame(
        {
            "timestamp": _timestamp(df[cols[0]].astype(str), df[cols[1]].astype(str)),
            "actual_mw": actual.where(actual > 0),
            "tepco_forecast_mw": pd.to_numeric(df[cols[3]], errors="coerce") * MAN_KW_TO_MW,
        }
    )


# --- Fetching with a raw-file cache ----------------------------------------------

def _cached(raw_dir: Path, name: str, url: str, refresh: bool) -> str | None:
    path = raw_dir / name
    if path.is_file() and not refresh:
        return _decode(path.read_bytes())
    raw = _download(url)
    if raw is None:
        return None
    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return _decode(raw)


def _months(start: tuple[int, int], end: tuple[int, int]):
    y, m = start
    while (y, m) <= end:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def load_demand(raw_dir: Path, today: date | None = None, refresh_recent: bool = True) -> pd.DataFrame:
    """Hourly demand since 2016: yearly archive, then monthly area files.

    Area files win where both exist (they are the newer, finer source).
    Files for finished periods are cached forever; the current and previous
    month are re-downloaded when ``refresh_recent``.
    """
    today = today or date.today()
    frames = []
    for year in range(FIRST_YEAR, today.year + 1):
        text = _cached(raw_dir, f"juyo-{year}.csv", f"{BASE}/juyo-{year}.csv", refresh=refresh_recent and year >= today.year - 1)
        if text:
            frames.append(parse_yearly(text).assign(source="yearly"))

    recent = {(today.year, today.month)}
    prev = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
    recent.add(prev)
    for y, m in _months(FIRST_AREA_MONTH, (today.year, today.month)):
        name = f"eria_jukyu_{y}{m:02d}_03.csv"
        text = _cached(raw_dir, name, f"{BASE}/{name}", refresh=refresh_recent and (y, m) in recent)
        if text:
            frames.append(parse_area_month(text).assign(source="area"))

    df = pd.concat(frames, ignore_index=True)
    df["priority"] = (df["source"] == "area").astype(int)
    df = (
        df.sort_values(["timestamp", "priority"])
        .drop_duplicates("timestamp", keep="last")
        .drop(columns="priority")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return df


def update_demand(history: pd.DataFrame, raw_dir: Path, today: date | None = None) -> pd.DataFrame:
    """Committed history plus the current and previous month's area files.

    The daily job runs on a fresh machine with no download cache; this keeps
    it to two small requests instead of re-downloading ten years.
    """
    today = today or date.today()
    prev = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
    frames = [history[["timestamp", "demand_mw"]].assign(priority=0)]
    for y, m in (prev, (today.year, today.month)):
        name = f"eria_jukyu_{y}{m:02d}_03.csv"
        text = _cached(raw_dir, name, f"{BASE}/{name}", refresh=True)
        if text:
            frames.append(parse_area_month(text)[["timestamp", "demand_mw"]].assign(priority=1))
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["timestamp", "priority"])
        .drop_duplicates("timestamp", keep="last")
        .drop(columns="priority")
        .reset_index(drop=True)
    )


def fetch_today() -> pd.DataFrame:
    raw = _download(f"{BASE}/juyo-d1-j.csv")
    if raw is None:
        raise RuntimeError("TEPCO daily file not available")
    return parse_daily(_decode(raw))
