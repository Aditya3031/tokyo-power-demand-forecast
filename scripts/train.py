"""Walk-forward evaluation, final fit and a promotion gate.

For each of the last N complete months, every candidate is trained on all
data before that month and forecasts the whole month with exactly the
information available the day before: demand up to two days earlier and the
weather *forecast* issued the previous day (from Open-Meteo's archive of past
forecast runs). The same model given observed weather is reported as an
upper bound. The final LightGBM model is then fitted on everything and promoted
only if it passes the gate:

  1. it beats the seasonal-naive baseline by at least 25% MAPE, and
  2. its MAPE is not more than 15% worse than the production model's last
     evaluation (catches broken data or a bad code change).

Usage:  python scripts/train.py [--months 24] [--force]
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from tokyopower import paths
from tokyopower.features import FEATURES, TARGET, build_frame, training_rows
from tokyopower.models import LGBMForecaster, candidates, fit_predict, interval_metrics, metrics

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("train")

MIN_GAIN_VS_NAIVE = 0.25
MAX_REGRESSION = 1.15


def load_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows (observed weather) and evaluation rows whose weather is
    the forecast issued the day before — what the live model actually sees."""
    demand = pd.read_csv(paths.DEMAND, parse_dates=["timestamp"])
    observed = pd.read_csv(paths.WEATHER, parse_dates=["timestamp"])
    rows = training_rows(build_frame(demand, observed))
    forecast = pd.read_csv(paths.WEATHER_DAY_AHEAD, parse_dates=["timestamp"])
    as_forecast = (
        pd.concat([forecast.assign(_p=0), observed.assign(_p=1)], ignore_index=True)
        .sort_values(["timestamp", "_p"]).drop_duplicates("timestamp", keep="first").drop(columns="_p")
    )
    eval_rows = build_frame(demand, as_forecast).reindex(rows.index)
    eval_rows["_forecast_weather"] = eval_rows.index.isin(pd.DatetimeIndex(forecast["timestamp"]))
    return rows, eval_rows


def walk_forward(rows: pd.DataFrame, eval_rows: pd.DataFrame, months: int) -> tuple[dict, pd.DataFrame]:
    last_complete = (rows.index.max().to_period("M") - 1) if rows.index.max().day < 28 else rows.index.max().to_period("M")
    periods = pd.period_range(end=last_complete, periods=months, freq="M")
    preds = []
    for period in periods:
        start = period.start_time
        train = rows[rows.index < start]
        in_month = (rows.index >= start) & (rows.index <= period.end_time)
        observed, test = rows[in_month], eval_rows[in_month]
        if test.empty:
            continue
        out = pd.DataFrame({"actual": observed[TARGET]}, index=observed.index)
        for name in candidates():
            if name != "lgbm":
                out[name] = fit_predict(name, train, test)
        lg = LGBMForecaster().fit(train, train[TARGET])  # point + interval models
        out["lgbm"] = lg.predict(test)
        out["lgbm_lo"], out["lgbm_hi"] = lg.predict_interval(test)
        # Upper bound: the same model given the weather that actually happened.
        out["lgbm_observed_weather"] = lg.predict(observed)
        out["forecast_weather"] = test["_forecast_weather"].to_numpy()
        preds.append(out)
        scores = "  ".join(f"{n} {metrics(out['actual'], out[n])['mape']:.2f}%" for n in candidates())
        log.info("%s  %s", period, scores)
    all_preds = pd.concat(preds)
    summary = {name: metrics(all_preds["actual"], all_preds[name]) for name in candidates()}
    summary["lgbm"]["interval_80"] = interval_metrics(all_preds["actual"], all_preds["lgbm_lo"], all_preds["lgbm_hi"])
    summary["lgbm"]["with_observed_weather"] = metrics(all_preds["actual"], all_preds["lgbm_observed_weather"])
    summary["lgbm"]["share_hours_forecast_weather"] = float(all_preds["forecast_weather"].mean())
    return summary, all_preds


def breakdowns(preds: pd.DataFrame, rows: pd.DataFrame) -> dict:
    """LightGBM vs naive by season, day type and hour of day."""
    df = preds.join(rows[["day_type", "month", "hour"]])
    season = df["month"].map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                              6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
    out = {}
    for label, key in (("season", season), ("day_type", df["day_type"].map({0: "workday", 1: "saturday", 2: "sunday/holiday"}))):
        out[label] = {
            str(k): {m: round(metrics(g["actual"], g[m])["mape"], 2) for m in ("lgbm", "ridge", "naive_week")}
            for k, g in df.groupby(key)
        }
    out["hour"] = {int(h): round(metrics(g["actual"], g["lgbm"])["mape"], 2) for h, g in df.groupby("hour")}
    return out


def gate(summary: dict, previous: dict | None) -> tuple[bool, list[str]]:
    reasons = []
    new, naive = summary["lgbm"]["mape"], summary["naive_week"]["mape"]
    ok = True
    if new > naive * (1 - MIN_GAIN_VS_NAIVE):
        ok = False
        reasons.append(f"MAPE {new:.2f}% does not beat naive {naive:.2f}% by {MIN_GAIN_VS_NAIVE:.0%}")
    if previous:
        old = previous["walk_forward"]["lgbm"]["mape"]
        if new > old * MAX_REGRESSION:
            ok = False
            reasons.append(f"MAPE {new:.2f}% is >{MAX_REGRESSION - 1:.0%} worse than production {old:.2f}%")
        else:
            reasons.append(f"MAPE {new:.2f}% vs production {old:.2f}%")
    reasons.append(f"beats naive-week by {(1 - new / naive):.0%}")
    return ok, reasons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, default=24)
    parser.add_argument("--force", action="store_true", help="promote even if the gate fails")
    args = parser.parse_args()

    rows, eval_rows = load_rows()
    log.info("training rows: %s (%s -> %s)", len(rows), rows.index.min(), rows.index.max())
    summary, preds = walk_forward(rows, eval_rows, args.months)
    for name, m in summary.items():
        log.info("%-11s MAPE %.2f%%  peak MAPE %.2f%%  RMSE %.0f MW", name, m["mape"], m["peak_mape"], m["rmse_mw"])
    log.info("lgbm with observed weather (upper bound): MAPE %.2f%%; forecast weather on %.0f%% of hours",
             summary["lgbm"]["with_observed_weather"]["mape"], 100 * summary["lgbm"]["share_hours_forecast_weather"])

    final = LGBMForecaster().fit(rows, rows[TARGET])
    previous = json.loads(paths.REPORT.read_text(encoding="utf-8")) if paths.REPORT.is_file() else None
    ok, reasons = gate(summary, previous)
    log.info("gate: %s - %s", "PASS" if ok else "FAIL", "; ".join(reasons))
    if not ok and not args.force:
        raise SystemExit("Model not promoted; production model unchanged.")

    paths.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "trained_until": str(rows.index.max())}, paths.MODEL, compress=3)
    hourly = preds[["actual", "lgbm", "lgbm_lo", "lgbm_hi", "lgbm_observed_weather", "ridge", "naive_week"]].round(0)
    hourly.to_csv(paths.ARTIFACTS / "backtest_hourly.csv.gz", index_label="timestamp")
    # Daily-resolution backtest for the dashboard (hourly would bloat the site).
    daily = preds[["actual", "lgbm", "ridge", "naive_week"]].resample("D").agg(["mean", "max"])
    daily.columns = [f"{a}_{b}" for a, b in daily.columns]
    report = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "trained_until": str(rows.index.max()),
        "training_rows": int(len(rows)),
        "walk_forward_months": args.months,
        "walk_forward": summary,
        "breakdowns": breakdowns(preds, rows),
        "feature_importance": dict(list(final.importance().items())[:15]),
        "gate": {"passed": ok, "reasons": reasons},
    }
    paths.REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    paths.SITE_DATA.mkdir(parents=True, exist_ok=True)
    (paths.SITE_DATA / "report.json").write_text(json.dumps(report), encoding="utf-8")
    daily.round(0).reset_index().assign(timestamp=lambda d: d["timestamp"].dt.strftime("%Y-%m-%d")).to_json(
        paths.SITE_DATA / "backtest_daily.json", orient="records"
    )
    log.info("saved %s", paths.MODEL)


if __name__ == "__main__":
    main()
