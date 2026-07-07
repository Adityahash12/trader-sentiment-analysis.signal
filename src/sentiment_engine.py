"""
sentiment_engine.py

Builds a 0-100 "Fear & Greed" style sentiment score for ANY ticker (stock or
crypto), from first principles, using four components inspired by (but not a
copy of) CNN's methodology:

  1. Momentum   - price vs. its 125-day moving average
  2. Strength   - 14-day RSI (relative strength)
  3. Volatility - realized volatility percentile vs. its own trailing 1yr
                  history (or VIX percentile, when available, for equities)
  4. Trend      - slope of a linear regression over the last 20 sessions

Each component is normalized to 0-100 and averaged. For crypto tickers, the
real Alternative.me index (if available) is blended in at 40% weight so the
score reflects the actual public crypto sentiment reading, not only our
synthetic proxy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BUCKETS = [
    (0, 20, "Extreme Fear"),
    (20, 40, "Fear"),
    (40, 60, "Neutral"),
    (60, 80, "Greed"),
    (80, 101, "Extreme Greed"),
]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def _rolling_slope(close: pd.Series, window: int = 20) -> pd.Series:
    def slope(vals):
        x = np.arange(len(vals))
        if np.all(vals == vals[0]):
            return 0.0
        coef = np.polyfit(x, vals, 1)[0]
        return coef / (np.mean(vals) + 1e-9)  # normalize by price level

    return close.rolling(window).apply(lambda v: slope(v.values), raw=False)


def _percentile_rank(series: pd.Series, window: int = 252) -> pd.Series:
    return series.rolling(window, min_periods=20).apply(
        lambda w: (w.rank(pct=True).iloc[-1] * 100), raw=False
    )


def label_for_score(score: float) -> str:
    for lo, hi, label in BUCKETS:
        if lo <= score < hi:
            return label
    return "Extreme Greed"


def compute_sentiment(
    price_df: pd.DataFrame,
    vix_df: pd.DataFrame | None = None,
    crypto_fng_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a DataFrame indexed by date with component scores, the blended
    0-100 sentiment score, and its bucket label."""
    close = price_df["Close"]

    momentum = (close / close.rolling(125).mean() - 1) * 100
    momentum_score = (100 / (1 + np.exp(-momentum * 2))).clip(0, 100)  # squash to 0-100

    strength_score = _rsi(close, 14)

    realized_vol = close.pct_change().rolling(20).std() * np.sqrt(252) * 100
    if vix_df is not None and not vix_df.empty:
        vol_series = vix_df["vix"].reindex(price_df.index).ffill()
    else:
        vol_series = realized_vol
    # High volatility => fear, so invert the percentile.
    vol_percentile = _percentile_rank(vol_series)
    volatility_score = 100 - vol_percentile

    slope = _rolling_slope(close, 20)
    trend_score = (100 / (1 + np.exp(-slope * 50))).clip(0, 100)

    out = pd.DataFrame(
        {
            "momentum_score": momentum_score,
            "strength_score": strength_score,
            "volatility_score": volatility_score,
            "trend_score": trend_score,
        }
    )
    out["synthetic_score"] = out.mean(axis=1)

    if crypto_fng_df is not None and not crypto_fng_df.empty:
        fng = crypto_fng_df.set_index("date")["fng_value"].reindex(out.index).ffill()
        out["crypto_fng_value"] = fng
        out["sentiment_score"] = (0.6 * out["synthetic_score"] + 0.4 * fng.fillna(out["synthetic_score"]))
    else:
        out["sentiment_score"] = out["synthetic_score"]

    out["sentiment_label"] = out["sentiment_score"].apply(
        lambda s: label_for_score(s) if pd.notna(s) else "Unknown"
    )
    return out
