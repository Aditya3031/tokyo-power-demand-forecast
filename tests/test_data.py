"""TEPCO file parsers, on text shaped exactly like the published CSVs."""
from datetime import date

import pandas as pd

from tokyopower import data

YEARLY = """2025/7/22 5:40 UPDATE

DATE,TIME,実績(万kW)
2024/1/1,0:00,2402
2024/1/1,1:00,2286
2024/1/1,2:00,0
"""

AREA = """単位[MW平均],,,供給力
DATE,TIME,エリア需要,原子力,火力(LNG),太陽光発電実績,太陽光出力制御量,風力発電実績,合計
2026/11/1,0:00,21530,1309,9602,0,0,187,21530
2026/11/1,0:30,20770,1308,8687,0,0,197,20770
2026/11/1,1:00,20000,1308,8687,0,0,200,20000
"""

DAILY = """2026/12/20 2:15 UPDATE
ピーク時供給力(万kW),時間帯
4495,18:00〜19:00

DATE,TIME,当日実績(万kW),予測値(万kW),使用率(%),供給力(万kW)
2026/12/20,0:00,2670,2653,86,3100
2026/12/20,1:00,0,2556,,3035

最大使用率(%),時間帯
86,0:00〜1:00
"""


def test_parse_yearly_converts_to_mw_and_drops_zero():
    df = data.parse_yearly(YEARLY)
    assert list(df["demand_mw"]) == [24020.0, 22860.0]
    assert str(df["timestamp"].iloc[1]) == "2024-01-01 01:00:00"


def test_parse_area_month_averages_half_hours():
    df = data.parse_area_month(AREA)
    assert len(df) == 2
    first = df.iloc[0]
    assert first["demand_mw"] == (21530 + 20770) / 2
    assert first["wind_mw"] == (187 + 197) / 2
    assert first["solar_mw"] == 0


def test_parse_daily_reads_forecast_and_missing_actuals():
    df = data.parse_daily(DAILY)
    assert len(df) == 2
    assert df["tepco_forecast_mw"].tolist() == [26530.0, 25560.0]
    assert df["actual_mw"].iloc[0] == 26700.0 and df["actual_mw"].isna().iloc[1]


def test_months_iterator_crosses_year():
    assert list(data._months((2023, 11), (2024, 2))) == [(2023, 11), (2023, 12), (2024, 1), (2024, 2)]


def test_update_demand_prefers_fresh_area_rows(tmp_path, monkeypatch):
    history = pd.DataFrame({"timestamp": pd.date_range("2026-11-30 22:00", periods=4, freq="h"), "demand_mw": [1.0, 2.0, 3.0, 4.0]})
    fresh = pd.DataFrame({"timestamp": pd.date_range("2026-12-01 00:00", periods=3, freq="h"), "demand_mw": [30.0, 40.0, 50.0]})
    monkeypatch.setattr(data, "_cached", lambda raw, name, url, refresh: "x" if name.endswith("202612_03.csv") else None)
    monkeypatch.setattr(data, "parse_area_month", lambda text: fresh)
    out = data.update_demand(history, tmp_path, today=date(2026, 12, 19))
    assert out["demand_mw"].tolist() == [1.0, 2.0, 30.0, 40.0, 50.0]
