"""Forecasting models and metrics.

Candidates, from naive to learned:

* ``naive_week``  — same hour one week earlier (lag 168h)
* ``naive_2day``  — same hour two days earlier (lag 48h, the freshest honest lag)
* ``ridge``       — linear model with temperature splines and hour × day-type
                    one-hots: the classic statistical load-forecasting setup
* ``lgbm``        — gradient-boosted trees on all features

The LightGBM model also gets two quantile models (10th and 90th percentile),
conformally calibrated, that turn the point forecast into an 80% interval.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from tokyopower.features import FEATURES, LAGS, TARGET

QUANTILES = (0.1, 0.9)
LGBM_PARAMS = dict(
    n_estimators=900,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=-1,
)
CATEGORICAL = ["hour", "dow", "day_type"]


# --- Metrics -----------------------------------------------------------------

def metrics(y: pd.Series, pred: pd.Series) -> dict:
    """Hourly errors plus the error on each day's peak (what grid operators plan for)."""
    y, pred = y.astype(float), pred.astype(float)
    err = pred - y
    days = y.index.normalize()
    peak_true = y.groupby(days).max()
    peak_pred = pred.groupby(days).max()
    return {
        "mape": float((err.abs() / y).mean() * 100),
        "mae_mw": float(err.abs().mean()),
        "rmse_mw": float(np.sqrt((err**2).mean())),
        "bias_mw": float(err.mean()),
        "peak_mape": float(((peak_pred - peak_true).abs() / peak_true).mean() * 100),
        "hours": int(len(y)),
    }


def interval_metrics(y: pd.Series, lo: pd.Series, hi: pd.Series) -> dict:
    inside = (y >= lo) & (y <= hi)
    return {"coverage": float(inside.mean()), "mean_width_mw": float((hi - lo).mean())}


# --- Models ------------------------------------------------------------------

class Naive:
    def __init__(self, lag: str):
        self.lag = lag

    def fit(self, X, y):
        return self

    def predict(self, X) -> np.ndarray:
        return X[self.lag].to_numpy(dtype=float)


def make_ridge():
    numeric_spline = ["temperature_2m", "temp_24h_mean", "apparent_temperature"]
    numeric_linear = [
        "relative_humidity_2m", "shortwave_radiation", "cloud_cover", "precipitation",
        "doy_sin", "doy_cos", "is_bridge", "is_obon", "is_year_end", "is_golden_week",
        *[c for c in LAGS],
    ]
    pre = ColumnTransformer(
        [
            ("spline", SplineTransformer(n_knots=8, degree=3), numeric_spline),
            ("onehot", OneHotEncoder(handle_unknown="ignore"), ["hour", "dow", "day_type", "month"]),
            ("hour_x_day", OneHotEncoder(handle_unknown="ignore"), ["hour_day"]),
            ("scale", StandardScaler(), numeric_linear),
        ]
    )
    return make_pipeline(pre, Ridge(alpha=3.0))


def ridge_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["hour_day"] = X["hour"].astype(int) * 10 + X["day_type"].astype(int)
    return X


@dataclass
class LGBMForecaster:
    """Point model + conformally calibrated 80% interval.

    The target is demand relative to the trailing weekly mean: the level of demand
    shifts from year to year (efficiency, rooftop solar), which trees cannot
    extrapolate, and the ratio keeps it stationary.

    Intervals use conformalized quantile regression (Romano et al., 2019):
    10th/90th-percentile models are fitted on all but the most recent
    ``calibration_days``; on that held-out window we measure how far actuals
    fall outside the band and widen it by the matching quantile of those
    misses. Raw GBM quantiles are badly overconfident (≈50% coverage for a
    nominal 80% in our backtest); calibration fixes that with a finite-sample
    guarantee under exchangeability.
    """

    params: dict = field(default_factory=lambda: dict(LGBM_PARAMS))
    with_intervals: bool = True
    calibration_days: int = 120
    coverage: float = QUANTILES[1] - QUANTILES[0]

    def _fit_one(self, X, ratio, **extra):
        model = lgb.LGBMRegressor(**{**self.params, **extra})
        model.fit(X, ratio, categorical_feature=CATEGORICAL)
        return model

    def fit(self, X: pd.DataFrame, y: pd.Series):
        X = X[FEATURES]
        ratio = y / X["week_mean"]
        self.point_ = self._fit_one(X, ratio)
        self.quantiles_ = {}
        self.conformal_ = 0.0
        if self.with_intervals:
            cutoff = X.index.max() - pd.Timedelta(days=self.calibration_days)
            proper, cal = X.index <= cutoff, X.index > cutoff
            if cal.sum() < 24 * 14 or proper.sum() < 24 * 60:  # too little data: uncalibrated
                proper, cal = np.ones(len(X), bool), None
            for q in QUANTILES:
                self.quantiles_[q] = self._fit_one(X[proper], ratio[proper], objective="quantile", alpha=q)
            if cal is not None:
                lo = self.quantiles_[QUANTILES[0]].predict(X[cal])
                hi = self.quantiles_[QUANTILES[1]].predict(X[cal])
                r = ratio[cal].to_numpy()
                scores = np.maximum(lo - r, r - hi)
                n = len(scores)
                level = min(1.0, self.coverage * (1 + 1 / n))
                self.conformal_ = float(np.quantile(scores, level))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[FEATURES]
        return self.point_.predict(X) * X["week_mean"].to_numpy()

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = X[FEATURES]
        level = X["week_mean"].to_numpy()
        lo = (self.quantiles_[QUANTILES[0]].predict(X) - self.conformal_) * level
        hi = (self.quantiles_[QUANTILES[1]].predict(X) + self.conformal_) * level
        point = self.predict(X)
        return np.minimum(lo, point), np.maximum(hi, point)

    def importance(self) -> dict[str, float]:
        gain = self.point_.booster_.feature_importance(importance_type="gain")
        total = gain.sum() or 1.0
        return {f: float(g / total) for f, g in sorted(zip(FEATURES, gain), key=lambda t: -t[1])}


def candidates() -> dict:
    return {
        "naive_week": lambda: Naive("lag_168"),
        "naive_2day": lambda: Naive("lag_48"),
        "ridge": make_ridge,
        "lgbm": lambda: LGBMForecaster(with_intervals=False),
    }


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    model = candidates()[name]()
    if name == "ridge":
        model.fit(ridge_frame(train[FEATURES]), train[TARGET])
        return model.predict(ridge_frame(test[FEATURES]))
    model.fit(train[FEATURES] if name != "lgbm" else train, train[TARGET])
    return model.predict(test[FEATURES] if name != "lgbm" else test)
