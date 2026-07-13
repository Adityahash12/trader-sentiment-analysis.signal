"""
main.py

CLI entry point. Example usage:

    python main.py --ticker AAPL --start 2023-01-01 --end 2025-01-01
    python main.py --ticker BTC-USD --genai
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_fetcher import (
    fetch_price_history,
    fetch_vix,
    fetch_crypto_fear_greed,
    is_crypto_ticker,
    load_offline_price_history,
    load_offline_crypto_fear_greed,
)
from src.sentiment_engine import compute_sentiment
from src.time_series_analysis import decompose, volatility_regime, forecast_price
from src.signal_engine import generate_signal
from src import genai_insights

OUTPUT_DIR = Path("outputs")


def parse_args():
    p = argparse.ArgumentParser(description="Sentiment-driven trading signal engine")
    p.add_argument("--ticker", required=True, help="e.g. AAPL, TSLA, BTC-USD, ETH-USD")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--horizon", type=int, default=5, help="Forecast horizon in trading days")
    p.add_argument("--genai", action="store_true", help="Include local LLM-generated commentary")
    p.add_argument(
        "--offline",
        action="store_true",
        help="Use bundled synthetic sample_data/ instead of live network calls (demo/CI mode)",
    )
    return p.parse_args()


def run(ticker: str, start: str, end: str | None, horizon: int, use_genai: bool, offline: bool = False) -> dict:
    if offline:
        print(f"[offline mode] Loading synthetic sample data for {ticker} (see sample_data/README.md)...")
        price_df = load_offline_price_history(ticker)
    else:
        print(f"Fetching price history for {ticker}...")
        price_df = fetch_price_history(ticker, start, end)

    vix_df = None
    crypto_fng_df = None
    if is_crypto_ticker(ticker):
        if offline:
            crypto_fng_df = load_offline_crypto_fear_greed()
        else:
            print("Crypto ticker detected: pulling real Alternative.me Fear & Greed Index...")
            crypto_fng_df = fetch_crypto_fear_greed()
    elif not offline:
        try:
            print("Equity ticker detected: pulling ^VIX as a volatility/fear proxy...")
            vix_df = fetch_vix(start, end)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Could not fetch VIX, falling back to realized volatility only: {exc}")

    sentiment_df = compute_sentiment(price_df, vix_df=vix_df, crypto_fng_df=crypto_fng_df)
    decomposition_df = decompose(price_df["Close"])
    vol_regime = volatility_regime(price_df["Close"])
    forecast = forecast_price(price_df["Close"], horizon_days=horizon)

    latest = sentiment_df.iloc[-1]
    latest_vol_regime = vol_regime.iloc[-1]

    trend_series = decomposition_df["trend"].dropna()
    if len(trend_series) >= 2:
        decomposition_trend_direction = "up" if trend_series.iloc[-1] > trend_series.iloc[-6 if len(trend_series) > 6 else 0] else "down"
    else:
        decomposition_trend_direction = "unknown"

    signal = generate_signal(
        sentiment_label=latest["sentiment_label"],
        sentiment_score=float(latest["sentiment_score"]),
        rsi=float(latest["strength_score"]),
        trend_score=float(latest["trend_score"]),
        forecast=forecast,
        volatility_regime=latest_vol_regime,
    )

    metrics = {
        "ticker": ticker,
        "as_of": str(price_df.index[-1].date()),
        "last_close": float(price_df["Close"].iloc[-1]),
        "sentiment_score": round(float(latest["sentiment_score"]), 1),
        "sentiment_label": latest["sentiment_label"],
        "rsi": round(float(latest["strength_score"]), 1),
        "trend_score": round(float(latest["trend_score"]), 1),
        "volatility_regime": latest_vol_regime,
        "decomposition_trend_direction": decomposition_trend_direction,
        "forecast_method": forecast.method,
        "forecast_horizon_days": forecast.horizon_days,
        "forecast_expected_return_pct": round(forecast.expected_return_pct, 2),
        "forecast_direction": forecast.expected_direction,
        "signal_action": signal.action,
        "signal_confidence": signal.confidence,
        "signal_rationale": signal.rationale,
    }

    if use_genai:
        print("Requesting GenAI commentary...")
        commentary = genai_insights.generate_commentary(metrics)
        metrics["genai_commentary"] = commentary or "(GenAI commentary unavailable: transformers failed or is not installed.)"

    OUTPUT_DIR.mkdir(exist_ok=True)
    report_path = OUTPUT_DIR / f"{ticker.replace('/', '_')}_report.json"
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    _plot(ticker, price_df, sentiment_df, signal, report_path.with_suffix(".png"))

    _print_report(metrics)
    return metrics


def _plot(ticker, price_df, sentiment_df, signal, out_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(price_df.index, price_df["Close"], color="black", linewidth=1.2)
    ax1.set_title(f"{ticker} — Price & Sentiment  |  Signal: {signal.action} ({signal.confidence}% confidence)")
    ax1.set_ylabel("Close price")

    ax2.plot(sentiment_df.index, sentiment_df["sentiment_score"], color="tab:blue")
    ax2.axhspan(0, 20, color="darkred", alpha=0.15, label="Extreme Fear")
    ax2.axhspan(20, 40, color="red", alpha=0.10, label="Fear")
    ax2.axhspan(40, 60, color="gray", alpha=0.08, label="Neutral")
    ax2.axhspan(60, 80, color="green", alpha=0.10, label="Greed")
    ax2.axhspan(80, 100, color="darkgreen", alpha=0.15, label="Extreme Greed")
    ax2.set_ylabel("Sentiment score (0-100)")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper left", fontsize=7, ncol=5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _print_report(metrics: dict):
    print("\n" + "=" * 60)
    print(f"  {metrics['ticker']}  —  as of {metrics['as_of']}")
    print("=" * 60)
    print(f"Last close:        {metrics['last_close']:.2f}")
    print(f"Sentiment:         {metrics['sentiment_label']} ({metrics['sentiment_score']}/100)")
    print(f"RSI:               {metrics['rsi']}")
    print(f"Trend score:       {metrics['trend_score']}")
    print(f"Volatility regime: {metrics['volatility_regime']}")
    print(f"Decomp. trend:     {metrics['decomposition_trend_direction']}")
    print(
        f"Forecast ({metrics['forecast_method']}, {metrics['forecast_horizon_days']}d): "
        f"{metrics['forecast_expected_return_pct']:+.2f}% ({metrics['forecast_direction']})"
    )
    print(f"\n>>> SIGNAL: {metrics['signal_action']}  (confidence {metrics['signal_confidence']}%)")
    for r in metrics["signal_rationale"]:
        print(f"   - {r}")
    if "genai_commentary" in metrics:
        print("\n--- GenAI commentary ---")
        print(metrics["genai_commentary"])
    print("\nNot financial advice — educational demo only.\n")


if __name__ == "__main__":
    args = parse_args()
    run(args.ticker, args.start, args.end, args.horizon, args.genai, args.offline)
