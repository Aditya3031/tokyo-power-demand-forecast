"""Daily forecast job: forecast today and tomorrow, score past forecasts,
write the dashboard data.

Run each morning (Japan time) after scripts/update_data.py:

* today    — same-day horizon, comparable with TEPCO's published forecast
* tomorrow — the day-ahead forecast

Every forecast is appended to data/forecast_log.csv the first time it is made
(later runs never overwrite it), so live accuracy is measured on forecasts
exactly as they were published.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

from tokyopower import paths, weather
from tokyopower.features import TARGET, build_frame
from tokyopower.models import metrics

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("forecast")

JST = timezone(timedelta(hours=9))
LOG = paths.DATA / "forecast_log.csv"
LIVE_WINDOW_DAYS = 30


def now_jst() -> datetime:
    return datetime.now(JST).replace(tzinfo=None)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    demand = pd.read_csv(paths.DEMAND, parse_dates=["timestamp"])
    history = pd.read_csv(paths.WEATHER, parse_dates=["timestamp"])
    recent = weather.fetch_recent(past_days=14, forecast_days=3)
    w = (
        pd.concat([history.assign(_p=0), recent.assign(_p=1)], ignore_index=True)
        .sort_values(["timestamp", "_p"])
        .drop_duplicates("timestamp", keep="first")
        .drop(columns="_p")
    )
    return demand, w


def make_forecasts(model, frame: pd.DataFrame, issued: datetime) -> pd.DataFrame:
    today = pd.Timestamp(issued.date())
    out = []
    for horizon, day in (("same_day", today), ("day_ahead", today + pd.Timedelta(days=1))):
        rows = frame[(frame.index >= day) & (frame.index < day + pd.Timedelta(days=1))]
        missing = rows[["lag_48", "week_mean", "temperature_2m"]].isna().any(axis=1)
        if len(rows) < 24 or missing.any():
            log.warning("cannot forecast %s: inputs incomplete (%d rows, %d missing)", day.date(), len(rows), int(missing.sum()))
            continue
        point = model.predict(rows)
        lo, hi = model.predict_interval(rows)
        out.append(
            pd.DataFrame(
                {
                    "timestamp": rows.index,
                    "horizon": horizon,
                    "forecast_mw": np.round(point),
                    "lo_mw": np.round(lo),
                    "hi_mw": np.round(hi),
                    "issued_at": issued.strftime("%Y-%m-%d %H:%M"),
                }
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def append_log(new: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(LOG, parse_dates=["timestamp"]) if LOG.is_file() else pd.DataFrame()
    merged = pd.concat([old, new], ignore_index=True).drop_duplicates(["timestamp", "horizon"], keep="first")
    merged = merged.sort_values(["timestamp", "horizon"])
    merged.to_csv(LOG, index=False)
    return merged


def live_scores(forecast_log: pd.DataFrame, demand: pd.DataFrame, tepco: pd.DataFrame, until: pd.Timestamp) -> dict:
    """Accuracy of logged forecasts over the last 30 days with complete actuals."""
    actual = demand.set_index("timestamp")[TARGET]
    start = until - pd.Timedelta(days=LIVE_WINDOW_DAYS)
    scores = {}
    for horizon in ("same_day", "day_ahead"):
        f = forecast_log[forecast_log["horizon"] == horizon].set_index("timestamp")["forecast_mw"]
        joined = pd.concat([actual.rename("actual"), f.rename("ours")], axis=1, join="inner").dropna()
        joined = joined[(joined.index >= start) & (joined.index < until)]
        if len(joined) >= 24:
            scores[horizon] = metrics(joined["actual"], joined["ours"])
    t = tepco.set_index("timestamp")["tepco_forecast_mw"] if not tepco.empty else pd.Series(dtype=float)
    joined = pd.concat([actual.rename("actual"), t.rename("tepco")], axis=1, join="inner").dropna()
    joined = joined[(joined.index >= start) & (joined.index < until)]
    if len(joined) >= 24:
        scores["tepco"] = metrics(joined["actual"], joined["tepco"])
    # Head-to-head on exactly the same hours.
    sd = forecast_log[forecast_log["horizon"] == "same_day"].set_index("timestamp")["forecast_mw"]
    both = pd.concat([actual.rename("actual"), sd.rename("ours"), t.rename("tepco")], axis=1, join="inner").dropna()
    both = both[(both.index >= start) & (both.index < until)]
    if len(both) >= 24:
        scores["head_to_head"] = {
            "hours": int(len(both)),
            "ours_mape": metrics(both["actual"], both["ours"])["mape"],
            "tepco_mape": metrics(both["actual"], both["tepco"])["mape"],
        }
    return scores


def main() -> None:
    issued = now_jst()
    bundle = joblib.load(paths.MODEL)
    model = bundle["model"]
    demand, w = load_inputs()
    horizon_end = pd.Timestamp(issued.date()) + pd.Timedelta(days=2) - pd.Timedelta(hours=1)
    frame = build_frame(demand, w, until=horizon_end)

    new = make_forecasts(model, frame, issued)
    forecast_log = append_log(new) if not new.empty else (pd.read_csv(LOG, parse_dates=["timestamp"]) if LOG.is_file() else pd.DataFrame())
    tepco = pd.read_csv(paths.TEPCO_FORECASTS, parse_dates=["timestamp"]) if paths.TEPCO_FORECASTS.is_file() else pd.DataFrame()

    # Hours with a complete actual: everything before the latest published hour.
    until = demand["timestamp"].max().normalize()
    scores = live_scores(forecast_log, demand, tepco, until) if not forecast_log.empty else {}

    # Dashboard payload.
    window_start = pd.Timestamp(issued.date()) - pd.Timedelta(days=14)
    actual = demand[demand["timestamp"] >= window_start].set_index("timestamp")[TARGET]
    recent = pd.DataFrame({"actual": actual})
    if not forecast_log.empty:
        for horizon in ("same_day", "day_ahead"):
            f = forecast_log[forecast_log["horizon"] == horizon].set_index("timestamp")
            recent[horizon] = f["forecast_mw"].reindex(recent.index)
    if not tepco.empty:
        recent["tepco"] = tepco.set_index("timestamp")["tepco_forecast_mw"].reindex(recent.index)
    day_temp = frame["temperature_2m"]
    upcoming = new.copy()
    if not upcoming.empty:
        upcoming["temperature_c"] = day_temp.reindex(upcoming["timestamp"]).round(1).to_numpy()
        tep = tepco.set_index("timestamp")["tepco_forecast_mw"] if not tepco.empty else pd.Series(dtype=float)
        upcoming["tepco_mw"] = tep.reindex(upcoming["timestamp"]).to_numpy()
        upcoming["actual_mw"] = demand.set_index("timestamp")[TARGET].reindex(upcoming["timestamp"]).to_numpy()

    def records(df: pd.DataFrame) -> list[dict]:
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
        return json.loads(df.to_json(orient="records"))

    payload = {
        "issued_at": issued.strftime("%Y-%m-%d %H:%M JST"),
        "model_trained_until": bundle["trained_until"],
        "forecast": records(upcoming) if not upcoming.empty else [],
        "recent": records(recent.reset_index()),
        "live_scores": scores,
    }
    paths.SITE_DATA.mkdir(parents=True, exist_ok=True)
    (paths.SITE_DATA / "forecast.json").write_text(json.dumps(payload), encoding="utf-8")
    peak = upcoming[upcoming["horizon"] == "day_ahead"]["forecast_mw"].max() if not upcoming.empty else float("nan")
    log.info("issued %s: %d hourly forecasts; tomorrow's peak %.0f MW; live scores %s", payload["issued_at"], len(new), peak, list(scores))


if __name__ == "__main__":
    main()
