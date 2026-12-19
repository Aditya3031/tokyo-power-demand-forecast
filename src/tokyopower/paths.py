"""Repository paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"                      # downloaded TEPCO files (git-ignored cache)
DEMAND = DATA / "demand_hourly.csv.gz"  # merged hourly demand, committed
WEATHER = DATA / "weather_hourly.csv.gz"  # archive weather history, committed
WEATHER_DAY_AHEAD = DATA / "weather_day_ahead.csv.gz"  # archived 1-day-ahead weather forecasts, for honest backtests
TEPCO_FORECASTS = DATA / "tepco_forecasts.csv"  # TEPCO's own day forecasts, archived daily
ARTIFACTS = ROOT / "artifacts"
MODEL = ARTIFACTS / "model.joblib"
REPORT = ARTIFACTS / "report.json"
SITE = ROOT / "docs"
SITE_DATA = SITE / "data"
