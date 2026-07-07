"""
data_fetcher.py

Pulls price history for any stock or crypto ticker via yfinance, and — when the
ticker is a crypto pair — also pulls the real Bitcoin Fear & Greed Index from
the free Alternative.me API so crypto runs are grounded in the actual public
index rather than only our own synthetic one.
"""
from __future__ import annotations

import sys
import datetime as dt
from typing import Optional

import pandas as pd
import requests

CRYPTO_SUFFIXES = ("-USD", "-USDT", "-BTC", "-ETH")
ALTERNATIVE_ME_URL = "https://api.alternative.me/fng/"


def is_crypto_ticker(ticker: str) -> bool:
    return ticker.upper().endswith(CRYPTO_SUFFIXES)


def fetch_price_history(ticker: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """Fetch OHLCV history for any ticker yfinance supports (stocks, ETFs, or
    crypto pairs like BTC-USD / ETH-USD)."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit(
            "yfinance is required. Install with: pip install -r requirements.txt"
        ) from exc

    end = end or dt.date.today().isoformat()
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if df is None or df.empty:
        raise ValueError(
            f"No price data returned for '{ticker}'. Check the symbol and date range."
        )

    # yfinance sometimes returns MultiIndex columns for a single ticker; flatten them.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "date"
    return df


def fetch_crypto_fear_greed(limit: int = 0) -> pd.DataFrame:
    """Fetch the real historical Bitcoin Fear & Greed Index from Alternative.me.

    limit=0 returns the full available history. Returns columns:
    date, fng_value (0-100), fng_label (Extreme Fear ... Extreme Greed).
    """
    params = {"limit": limit, "format": "json"}
    try:
        resp = requests.get(ALTERNATIVE_ME_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        print(f"[warn] Could not reach Alternative.me Fear & Greed API: {exc}", file=sys.stderr)
        return pd.DataFrame(columns=["date", "fng_value", "fng_label"])

    rows = payload.get("data", [])
    records = [
        {
            "date": dt.datetime.utcfromtimestamp(int(r["timestamp"])).date(),
            "fng_value": int(r["value"]),
            "fng_label": r["value_classification"],
        }
        for r in rows
    ]
    out = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"])
    return out


def fetch_vix(start: str, end: Optional[str] = None) -> pd.DataFrame:
    """Fetch CBOE VIX (^VIX) as a volatility/fear proxy usable alongside any
    stock ticker's own realized volatility."""
    return fetch_price_history("^VIX", start, end)[["Close"]].rename(
        columns={"Close": "vix"}
    )


# ---------------------------------------------------------------------------
# Offline / demo mode — no network required. Uses the synthetic CSVs in
# sample_data/. Clearly NOT real market data; see sample_data/README.md.
# ---------------------------------------------------------------------------
import pathlib

SAMPLE_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "sample_data"


def load_offline_price_history(ticker: str) -> pd.DataFrame:
    path = SAMPLE_DATA_DIR / f"{ticker.upper()}_sample.csv"
    if not path.exists():
        available = [p.stem.replace("_sample", "") for p in SAMPLE_DATA_DIR.glob("*_sample.csv")]
        raise SystemExit(
            f"No offline sample data for '{ticker}'. Available offline tickers: {available}"
        )
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return df


def load_offline_crypto_fear_greed() -> pd.DataFrame:
    path = SAMPLE_DATA_DIR / "crypto_fear_greed_sample.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df
