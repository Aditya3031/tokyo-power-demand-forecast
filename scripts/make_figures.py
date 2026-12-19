"""README figures from the latest backtest (artifacts/backtest_hourly.csv.gz)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tokyopower import paths

OUT = paths.SITE / "img"
BLUE, INK, ORANGE, GREY = "#1f5fd6", "#14181f", "#d9480f", "#9aa3b2"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def heatwave_week(bt: pd.DataFrame) -> None:
    """The backtest week containing the highest demand: the hardest test."""
    peak = bt["actual"].idxmax()
    start = (peak - pd.Timedelta(days=3)).normalize()
    w = bt[(bt.index >= start) & (bt.index < start + pd.Timedelta(days=7))] / 1000
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.fill_between(w.index, w["lgbm_lo"], w["lgbm_hi"], color=BLUE, alpha=0.15, lw=0, label="80% interval")
    ax.plot(w.index, w["naive_week"], color=GREY, lw=1.2, ls="--", label="Same hour last week")
    ax.plot(w.index, w["actual"], color=INK, lw=2, label="Actual")
    ax.plot(w.index, w["lgbm"], color=BLUE, lw=1.8, label="Forecast (day-ahead)")
    ax.set_ylabel("Demand (GW)")
    ax.set_title(f"Week of the highest demand in the backtest ({peak:%d %b %Y}, {bt['actual'].max() / 1000:.1f} GW)", loc="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "peak_week.png")
    plt.close(fig)


def model_comparison(report: dict) -> None:
    wf = report["walk_forward"]
    labels = ["Same hour\nlast week", "Same hour\n2 days before", "Ridge\n(temp. splines)", "LightGBM", "LightGBM with\nobserved weather"]
    values = [wf["naive_week"]["mape"], wf["naive_2day"]["mape"], wf["ridge"]["mape"], wf["lgbm"]["mape"],
              wf["lgbm"]["with_observed_weather"]["mape"]]
    colors = [GREY, GREY, GREY, BLUE, "#9bb7ee"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylabel("MAPE (%)")
    ax.set_title("24-month walk-forward error (lower is better; last bar = upper bound)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "models.png")
    plt.close(fig)


def error_by_hour_and_season(bt: pd.DataFrame) -> None:
    ape = (bt["lgbm"] - bt["actual"]).abs() / bt["actual"] * 100
    season = bt.index.month.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                 6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
    table = ape.groupby([bt.index.hour, season]).mean().unstack()[["Spring", "Summer", "Autumn", "Winter"]]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for col, color in zip(table.columns, ["#2b8a3e", ORANGE, "#b7791f", BLUE]):
        ax.plot(table.index, table[col], marker="o", ms=3, lw=1.5, color=color, label=col)
    ax.set_xlabel("Hour of day (JST)")
    ax.set_ylabel("MAPE (%)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_title("Where the forecast is hardest", loc="left")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "error_by_hour.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bt = pd.read_csv(paths.ARTIFACTS / "backtest_hourly.csv.gz", parse_dates=["timestamp"], index_col="timestamp")
    report = json.loads(paths.REPORT.read_text(encoding="utf-8"))
    heatwave_week(bt)
    model_comparison(report)
    error_by_hour_and_season(bt)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
