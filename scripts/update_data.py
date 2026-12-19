"""Refresh demand and weather data (run daily by GitHub Actions).

Writes data/demand_hourly.csv.gz and data/weather_hourly.csv, and appends
today's TEPCO forecast to data/tepco_forecasts.csv so TEPCO's own accuracy
can be compared against ours over time (TEPCO does not archive it).
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from tokyopower import data, paths, weather

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("update")


def main() -> None:
    if paths.DEMAND.is_file():  # incremental: committed history + the last two months
        demand = data.update_demand(pd.read_csv(paths.DEMAND, parse_dates=["timestamp"]), paths.RAW)
    else:  # first run: full download (~10 years, cached in data/raw)
        demand = data.load_demand(paths.RAW)
    today = data.fetch_today()
    # Today's published actuals are newer than the monthly file.
    live = today.dropna(subset=["actual_mw"]).rename(columns={"actual_mw": "demand_mw"})[["timestamp", "demand_mw"]]
    demand = (
        pd.concat([demand[["timestamp", "demand_mw"]], live.assign(_p=1)], ignore_index=True)
        .assign(_p=lambda d: d["_p"].fillna(0))
        .sort_values(["timestamp", "_p"])
        .drop_duplicates("timestamp", keep="last")
        .drop(columns="_p")
    )
    demand.to_csv(paths.DEMAND, index=False, float_format="%.0f")
    log.info("demand: %s rows, %s -> %s", len(demand), demand.timestamp.min(), demand.timestamp.max())

    w = weather.load_weather(paths.WEATHER, start=demand.timestamp.min().date())
    log.info("weather: %s rows, until %s", len(w), w.timestamp.max())
    d1 = weather.load_day_ahead_archive(paths.WEATHER_DAY_AHEAD, start=date(2023, 6, 1))
    log.info("day-ahead weather forecasts archived: %s rows", len(d1))

    archive = pd.read_csv(paths.TEPCO_FORECASTS, parse_dates=["timestamp"]) if paths.TEPCO_FORECASTS.is_file() else pd.DataFrame()
    fresh = today[["timestamp", "tepco_forecast_mw"]].assign(retrieved=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M"))
    # Keep the earliest forecast seen for each hour: the closest thing to a day-ahead forecast.
    merged = pd.concat([archive, fresh], ignore_index=True).drop_duplicates("timestamp", keep="first")
    merged.sort_values("timestamp").to_csv(paths.TEPCO_FORECASTS, index=False, float_format="%.0f")
    log.info("tepco forecasts archived: %s hours", len(merged))


if __name__ == "__main__":
    main()
