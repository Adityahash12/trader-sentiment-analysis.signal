"""
time_series_analysis.py

Adds genuine time-series analysis on top of the raw price series:
  - Trend/seasonal/residual decomposition
  - Rolling volatility regime classification (low/normal/high)
  - Short-horizon price forecast via ARIMA, with a naive-drift fallback if
    statsmodels/ARIMA fails to converge (e.g. too little data).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


@dataclass
class ForecastResult:
    horizon_days: int
    forecast: pd.Series
    method: str
    expected_direction: str  # "up", "down", "flat"
    expected_return_pct: float


def decompose(close: pd.Series, period: int = 21) -> pd.DataFrame:
    """Additive trend/seasonal/residual decomposition via statsmodels, with a
    rolling-mean fallback if statsmodels isn't installed or there isn't
    enough history for a proper decomposition."""
    series = close.dropna()

    def _fallback():
        trend = series.rolling(period, center=True, min_periods=1).mean()
        return pd.DataFrame({"trend": trend, "seasonal": 0.0, "resid": series - trend})

    if len(series) < period * 2:
        return _fallback()

    try:
        from statsmodels.tsa.seasonal import seasonal_decompose

        result = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="freq")
        return pd.DataFrame(
            {"trend": result.trend, "seasonal": result.seasonal, "resid": result.resid}
        )
    except ImportError:
        return _fallback()


def volatility_regime(close: pd.Series, window: int = 20) -> pd.Series:
    """Classify each day's trailing realized volatility into low/normal/high
    relative to its own 1-year rolling distribution."""
    realized_vol = close.pct_change().rolling(window).std() * np.sqrt(252)
    q_low = realized_vol.rolling(252, min_periods=40).quantile(0.33)
    q_high = realized_vol.rolling(252, min_periods=40).quantile(0.66)

    def classify(v, lo, hi):
        if pd.isna(v) or pd.isna(lo) or pd.isna(hi):
            return "unknown"
        if v <= lo:
            return "low"
        if v >= hi:
            return "high"
        return "normal"

    return pd.Series(
        [classify(v, lo, hi) for v, lo, hi in zip(realized_vol, q_low, q_high)],
        index=close.index,
        name="volatility_regime",
    )


def forecast_price(close: pd.Series, horizon_days: int = 5) -> ForecastResult:
    """Forecast the next `horizon_days` closing prices with ARIMA; falls back
    to a naive drift model if ARIMA can't be fit (e.g. short history)."""
    series = close.dropna()

    try:
        from statsmodels.tsa.arima.model import ARIMA

        model = ARIMA(series, order=(2, 1, 2))
        fitted = model.fit()
        preds = fitted.forecast(steps=horizon_days)
        method = "ARIMA(2,1,2)"
    except Exception:
        # Naive drift fallback: extrapolate the recent average daily return.
        recent_returns = series.pct_change().tail(20).mean()
        last_price = series.iloc[-1]
        preds = pd.Series(
            [last_price * (1 + recent_returns) ** i for i in range(1, horizon_days + 1)]
        )
        method = "naive-drift"

    last_price = series.iloc[-1]
    final_forecast = preds.iloc[-1]
    expected_return_pct = float((final_forecast / last_price - 1) * 100)

    if expected_return_pct > 1.0:
        direction = "up"
    elif expected_return_pct < -1.0:
        direction = "down"
    else:
        direction = "flat"

    return ForecastResult(
        horizon_days=horizon_days,
        forecast=preds,
        method=method,
        expected_direction=direction,
        expected_return_pct=expected_return_pct,
    )
