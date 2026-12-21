# Tokyo Electricity Demand Forecast

[![CI](https://github.com/Aditya3031/tokyo-power-demand-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Aditya3031/tokyo-power-demand-forecast/actions/workflows/ci.yml) [![Daily forecast](https://github.com/Aditya3031/tokyo-power-demand-forecast/actions/workflows/daily-forecast.yml/badge.svg)](https://github.com/Aditya3031/tokyo-power-demand-forecast/actions/workflows/daily-forecast.yml)

Day-ahead, hourly electricity demand forecasting for the TEPCO service area (Tokyo and surrounding prefectures), retrained weekly and published every morning to a live dashboard.

**Live dashboard: https://aditya3031.github.io/tokyo-power-demand-forecast/**

[![Live dashboard](docs/img/dashboard.jpg)](https://aditya3031.github.io/tokyo-power-demand-forecast/)

| 24-month walk-forward backtest | MAPE | Daily peak MAPE | RMSE |
|---|---|---|---|
| Same hour last week (naive) | 8.69% | 9.98% | 4,104 MW |
| Same hour two days earlier (naive) | 10.38% | 12.12% | 4,508 MW |
| Ridge regression with temperature splines | 3.88% | 4.18% | 1,609 MW |
| **LightGBM (production)** | **2.85%** | **3.02%** | **1,260 MW** |

80% prediction interval: 77.2% empirical coverage, 2.9 GW average width.

![Forecast during the week of highest demand in the backtest](docs/img/peak_week.png)

## The problem

Every morning the grid operator has to commit generation for tomorrow. The question this project answers is: **at 06:30 JST on day D, what will demand be in each hour of day D+1, and how sure are we?**

That framing sets strict rules on what the model may use:

- **Demand** only up to the end of day D−1. TEPCO publishes yesterday's figures, so the most recent value is 25–48 hours before the target hour.
- **Weather** only as a *forecast* issued the day before, never what actually happened.
- **Calendar** knowledge is fine: holidays, Golden Week, Obon and the New Year shutdown are all known in advance.

A unit test (`tests/test_features.py`) changes every demand value from day D−1 onward and asserts that no feature changes. If a future value ever leaked into a feature, that test would fail.

## Data

| Source | What | Span |
|---|---|---|
| TEPCO Power Grid, でんき予報 `juyo-YYYY.csv` | hourly area demand (万kW) | Apr 2016 → Jul 2025 |
| TEPCO Power Grid, エリア需給実績 `eria_jukyu_YYYYMM_03.csv` | 30-min demand, solar and wind (MW) | Dec 2023 → today |
| TEPCO `juyo-d1-j.csv` | today's actuals and TEPCO's own forecast | daily snapshot |
| Open-Meteo archive | observed hourly weather for central Tokyo | 2016 → today |
| Open-Meteo previous model runs | weather forecasts as issued one day ahead | Jun 2023 → today |
| `jpholiday` | Japanese public holidays | — |

The two TEPCO series overlap for 19 months and agree to 0.09% on average; the newer area file wins where both exist. The CSVs are Shift-JIS and change layout between years, so `src/tokyopower/data.py` parses each format explicitly. The merged series has 93,962 hours with no gaps.

## Features

- **Calendar:** hour, weekday, day type (workday / Saturday / Sunday or holiday), bridge days between holidays, year-end shutdown, Obon and Golden Week flags, cyclic day of year.
- **Weather (forecast):** temperature, apparent temperature, humidity, solar radiation, cloud cover and precipitation; daily max and min; 24-hour mean (buildings respond to sustained heat, not one hour); heating and cooling degree hours.
- **Demand history:** same hour 2, 7 and 14 days earlier; the mean and max of day D−1; the trailing weekly mean.

## Models

All models are trained on everything before a month and scored on that month, for each of the last 24 months (*walk-forward*: no model ever sees its test period).

- **Naive baselines** set the bar any model has to clear.
- **Ridge regression** with spline-expanded temperature and an hour × day-type interaction is a strong linear benchmark.
- **LightGBM** predicts demand as a *ratio to the trailing weekly mean*, not in megawatts. The level of demand shifts by several percent from year to year (yearly mean 30.6–33.2 GW: efficiency gains, rooftop solar, the 2020 pandemic dip), and tree models cannot extrapolate outside the levels they were trained on. The ratio target removes that drift, so the model learns shape and weather response, and the level is multiplied back in.

### Honest weather

Most demand-forecasting backtests quietly use observed weather, which flatters the model: in production you only get a forecast. This one scores every hour on **the weather forecast that was actually available the day before**, from Open-Meteo's archive of past model runs. Tomorrow's temperature forecast for Tokyo is off by 1.18 °C on average.

The same LightGBM model given perfect (observed) weather scores 2.79% MAPE, so weather-forecast error costs only 0.06 points. Most of the remaining error is behavioural, not meteorological.

![Model comparison](docs/img/models.png)

### Calibrated uncertainty

LightGBM's 10th and 90th percentile models alone were badly overconfident: only 50% of actuals fell inside a band labelled 80%. The intervals are now **conformalized** (conformalized quantile regression, Romano et al. 2019). The quantile models are fitted on all but the last 120 days. On those held-out days we measure how far actuals fall outside the band, and widen the band by the matching quantile of those misses. That raised coverage to 77.2%, close to the 80% target.

### Where it struggles

![Error by hour and season](docs/img/error_by_hour.png)

- **Summer afternoons** are hardest (3.2% MAPE vs 2.7% in winter): air-conditioning load is steeply non-linear in temperature *and* humidity, and a 1 °C forecast miss at 35 °C costs more than at 15 °C.
- **Morning ramp (07:00–14:00)**: demand climbs fastest here, so small timing errors become large percentage errors.
- **Sundays and holidays** (3.1%) are rarer in the training data and more varied in behaviour than workdays (2.7%).
- **Solar**: rooftop PV is invisible to the grid and suppresses midday demand on clear days. Solar radiation is the 8th most important feature for this reason.

## Production pipeline

```
06:30 JST daily   (GitHub Actions)
  update_data.py   fetch new TEPCO files, today's live actuals and TEPCO's forecast,
                   observed weather, the new day-ahead weather forecast
  forecast.py      forecast today (same-day) and tomorrow (day-ahead) with intervals;
                   append to an append-only log; score published forecasts
                   against actuals and against TEPCO; write docs/data/*.json

Sunday 05:00 JST  (GitHub Actions)
  train.py         24-month walk-forward evaluation of every candidate, then
                   retrain on all data. Promotion gate: must beat the naive
                   baseline by ≥25% and must not be >15% worse than the
                   current production model, otherwise the old model stays.
```

The forecast log keeps only the **first** forecast ever published for each hour and horizon, so live accuracy can't be improved after the fact. The dashboard scores those published forecasts, both day-ahead and same-day, against actual demand and against TEPCO's own published forecast.

## Repository layout

```
src/tokyopower/   data.py (TEPCO parsers), weather.py, features.py, models.py, paths.py
scripts/          update_data.py, train.py, forecast.py, make_figures.py
tests/            parsing, leakage, models, gate, the daily forecast job
data/             merged demand + weather (committed; raw TEPCO downloads are cached, not committed)
artifacts/        production model, evaluation report, hourly backtest predictions
docs/             the GitHub Pages dashboard (plain HTML + SVG, no build step)
```

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                # Windows: set PYTHONPATH=src

python scripts/update_data.py        # first run downloads ~10 years of data (a few minutes)
python scripts/train.py --months 24  # walk-forward evaluation + gated retrain (~10 min)
python scripts/forecast.py           # today's and tomorrow's forecast
python -m pytest -q

cd docs && python -m http.server     # dashboard at http://localhost:8000
```

## Limitations and next steps

- Weather comes from a single grid point in central Tokyo; the TEPCO area spans nine prefectures. A population-weighted average of several points (Saitama, Chiba, Kanagawa) should help summer peaks.
- There is no direct solar-generation input yet. The area data includes PV output since Dec 2023, enough to model behind-the-meter solar explicitly once more history accumulates.
- Holiday behaviour is learned from about 10 examples of each holiday; a hierarchical treatment of rare days would make those forecasts more stable.

## License

MIT. Data © TEPCO Power Grid, Inc. and Open-Meteo (CC BY 4.0). This project is not affiliated with TEPCO.

## Behind the project

Why I built this, what I tried, what was hard and what I would improve next: [STORY.md](STORY.md).
