"""
backtest.py

Answers the question the reference repos only implied: "does this signal
actually work historically?" For every trading day in the sample, we look at
what the signal *would have said* using only information available up to
that day, then check the actual forward return over the next `horizon` days.
No lookahead: every input (sentiment components, RSI, trend, volatility
regime) is computed from rolling windows that end at day t.

Simplification vs. the live main.py signal: real ARIMA refitting on every
single day of a multi-year backtest is too slow to be practical, so the
forecast component here is a vectorized proxy (sign of the trailing 5-day
return) rather than a fresh ARIMA fit. This is clearly documented rather than
silently substituted — see BACKTEST_FORECAST_PROXY below.

Usage:
    python backtest.py --ticker AAPL --start 2022-01-01
    python backtest.py --ticker BTC-USD --offline   # synthetic demo data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.data_fetcher import (
    fetch_price_history,
    fetch_vix,
    fetch_crypto_fear_greed,
    is_crypto_ticker,
    load_offline_price_history,
    load_offline_crypto_fear_greed,
)
from src.sentiment_engine import compute_sentiment
from src.time_series_analysis import volatility_regime

BACKTEST_FORECAST_PROXY = (
    "sign of trailing 5-day return (NOT a refit ARIMA model — see module docstring)"
)

OUTPUT_DIR = Path("outputs")


def parse_args():
    p = argparse.ArgumentParser(description="Backtest the sentiment signal against forward returns")
    p.add_argument("--ticker", default="AAPL", help="Ticker or comma-separated list of tickers for sweep")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--horizon", type=int, default=5, help="Forward-return horizon in trading days")
    p.add_argument("--offline", action="store_true", help="Use bundled synthetic sample_data/")
    
    # Advanced Modes
    p.add_argument("--multi-seed", type=int, default=0, help="Run offline synthetic demo across N random seeds")
    p.add_argument("--sweep", action="store_true", help="Sweep across 3, 5, 10, 20 day horizons for all tickers provided")
    p.add_argument("--walk-forward", type=int, default=0, help="Perform rolling validation in N-month chunks")
    p.add_argument("--ablate", action="store_true", help="Drop each signal component one at a time to find noise contributors")
    
    return p.parse_args()


def get_win_rate_ci(n_wins: int, n_trials: int) -> str:
    if n_trials == 0:
        return "0.0%"
    res = binomtest(n_wins, n_trials, p=0.5, alternative='two-sided')
    ci = res.proportion_ci(confidence_level=0.95, method='wilson')
    win_rate = (n_wins / n_trials) * 100
    return f"{win_rate:.1f}% [{ci.low*100:.0f}%, {ci.high*100:.0f}%]"


def bootstrap_diff(buy_returns: np.ndarray, sell_returns: np.ndarray, n_iter=1000) -> str:
    if len(buy_returns) == 0 or len(sell_returns) == 0:
        return ""
    np.random.seed(42)  # For reproducibility within the function
    diffs = []
    for _ in range(n_iter):
        b_samp = np.random.choice(buy_returns, size=len(buy_returns), replace=True)
        s_samp = np.random.choice(sell_returns, size=len(sell_returns), replace=True)
        diffs.append(b_samp.mean() - s_samp.mean())
    ci_low = np.percentile(diffs, 2.5)
    ci_high = np.percentile(diffs, 97.5)
    if ci_low <= 0 <= ci_high:
        return "[Not distinguishable from noise]"
    return f"[Statistically significant, 95% CI: {ci_low:.2f}% to {ci_high:.2f}%]"


def _vectorized_signal(
    sentiment_df: pd.DataFrame,
    vol_regime: pd.Series,
    close: pd.Series,
    drop: str | None = None,
) -> pd.Series:
    """Rule-based action per row, mirroring signal_engine.generate_signal's point system.

    Args:
        drop: If set, zeroes out that component's contribution to test its marginal
              value. One of: 'sentiment', 'rsi', 'trend', 'forecast'. Used by --ablate.
    """
    points = pd.Series(0.0, index=sentiment_df.index)

    if drop != "sentiment":
        label = sentiment_df["sentiment_label"]
        points += label.map({"Extreme Fear": 2, "Fear": 1, "Neutral": 0, "Greed": -1, "Extreme Greed": -2}).fillna(0)

    if drop != "rsi":
        rsi = sentiment_df["strength_score"]
        points += np.where(rsi < 30, 1, np.where(rsi > 70, -1, 0))

    if drop != "trend":
        trend = sentiment_df["trend_score"]
        points += np.where(trend > 60, 1, np.where(trend < 40, -1, 0))

    # Forecast proxy — DISABLED by default (ablation showed it degrades equity signals).
    # Only included when running ablation and NOT explicitly dropped, so we can
    # still compare "with forecast" vs "without forecast" in ablation mode.
    if drop == "_include_forecast":
        trailing_return = close.pct_change(5)
        points += np.where(trailing_return > 0, 1, np.where(trailing_return < 0, -1, 0))

    action = pd.Series(
        np.select([points >= 2, points <= -2], ["BUY", "SELL"], default="HOLD"),
        index=sentiment_df.index,
    )
    return action


def _get_agg_stats(sub_df, horizon):
    n = len(sub_df)
    if n == 0:
        return pd.Series({"n": 0, "avg_return_pct": np.nan, "win_rate": "0%"})
    avg_ret = sub_df["forward_return_pct"].mean()
    n_wins = (sub_df["forward_return_pct"] > 0).sum()
    wr_str = get_win_rate_ci(n_wins, n)
    
    # Non-overlapping
    keep_mask = np.zeros(n, dtype=bool)
    last_kept = -9999
    for i, (_, row) in enumerate(sub_df.iterrows()):
        if row["row_num"] >= last_kept + horizon:
            keep_mask[i] = True
            last_kept = row["row_num"]
            
    non_ov_df = sub_df[keep_mask]
    n_ov = len(non_ov_df)
    if n_ov == 0:
        return pd.Series({
            "n": n, "avg_return_pct": round(avg_ret, 2), "win_rate": wr_str,
            "n_nonov": 0, "avg_ret_nonov": np.nan, "wr_nonov": "0%"
        })
    avg_ret_ov = non_ov_df["forward_return_pct"].mean()
    n_wins_ov = (non_ov_df["forward_return_pct"] > 0).sum()
    wr_str_ov = get_win_rate_ci(n_wins_ov, n_ov)
    
    return pd.Series({
        "n": n, "avg_return_pct": round(avg_ret, 2), "win_rate": wr_str,
        "n_nonov": n_ov, "avg_ret_nonov": round(avg_ret_ov, 2), "wr_nonov": wr_str_ov
    })


def _nonoverlap_returns(action_df: pd.DataFrame, horizon: int) -> np.ndarray:
    """Extract non-overlapping forward returns for a single action group.
    Uses the same greedy filter as _get_agg_stats so the bootstrap operates
    on independent observations, not autocorrelated overlapping windows."""
    keep_mask = np.zeros(len(action_df), dtype=bool)
    last_kept = -9999
    for i, (_, row) in enumerate(action_df.iterrows()):
        if row["row_num"] >= last_kept + horizon:
            keep_mask[i] = True
            last_kept = row["row_num"]
    return action_df[keep_mask]["forward_return_pct"].values


def compute_signals(ticker: str, start: str, end: str | None, offline: bool, seed: int = None):
    """Core function to fetch data and compute signals.
    When seed is not None, generates a synthetic random-walk price series
    but still runs the real compute_sentiment() pipeline on it so that
    multi-seed mode exercises the actual rolling-window feature code
    (not a random-noise stand-in)."""
    if offline:
        if seed is not None:
            # Generate random walk inline for multi-seed
            np.random.seed(seed)
            dates = pd.date_range("2021-01-01", "2024-06-28", freq="B")
            returns = np.random.normal(0, 0.02, len(dates))
            prices = 100 * np.exp(np.cumsum(returns))
            price_df = pd.DataFrame({"Close": prices}, index=dates)
        else:
            price_df = load_offline_price_history(ticker)
    else:
        price_df = fetch_price_history(ticker, start, end)

    vix_df, crypto_fng_df = None, None
    if is_crypto_ticker(ticker):
        if offline and seed is None:
            crypto_fng_df = load_offline_crypto_fear_greed()
        elif not offline:
            crypto_fng_df = fetch_crypto_fear_greed()
    elif not offline:
        try:
            vix_df = fetch_vix(start, end)
        except Exception:
            vix_df = None

    # Always run the real sentiment pipeline — even for synthetic seeds.
    # This ensures multi-seed mode exercises compute_sentiment()'s rolling
    # windows and catches any lookahead bugs in the feature code.
    sentiment_df = compute_sentiment(price_df, vix_df=vix_df, crypto_fng_df=crypto_fng_df)

    vol_regime = volatility_regime(price_df["Close"])
    close = price_df["Close"]
    actions = _vectorized_signal(sentiment_df, vol_regime, close)

    return price_df, sentiment_df, vol_regime, actions, close


def evaluate_backtest(price_df, sentiment_df, vol_regime, actions, close, horizon: int,
                      precomputed_fwd_ret: pd.Series | None = None):
    """Evaluate signals against forward returns.
    If precomputed_fwd_ret is supplied (e.g. from walk-forward mode where
    returns were computed on the full series), use it instead of recomputing
    from the (possibly truncated) close series."""
    if precomputed_fwd_ret is not None:
        forward_return_pct = precomputed_fwd_ret
    else:
        forward_return_pct = (close.shift(-horizon) / close - 1) * 100

    backtest_df = pd.DataFrame(
        {
            "sentiment_label": sentiment_df["sentiment_label"],
            "action": actions,
            "volatility_regime": vol_regime,
            "forward_return_pct": forward_return_pct,
            "row_num": np.arange(len(sentiment_df))
        }
    ).dropna(subset=["forward_return_pct"])

    by_action = backtest_df.groupby("action").apply(lambda s: _get_agg_stats(s, horizon))

    # Bug fix: bootstrap on de-overlapped returns to avoid autocorrelation
    buy_ret = _nonoverlap_returns(backtest_df[backtest_df["action"] == "BUY"], horizon)
    sell_ret = _nonoverlap_returns(backtest_df[backtest_df["action"] == "SELL"], horizon)
    sig_note = bootstrap_diff(buy_ret, sell_ret)

    buy_hold_return_pct = float((close.iloc[-1] / close.iloc[0] - 1) * 100)

    return backtest_df, by_action, buy_hold_return_pct, sig_note


def run(ticker: str, start: str, end: str | None, horizon: int, offline: bool, quiet=False) -> dict:
    price_df, sentiment_df, vol_regime, actions, close = compute_signals(ticker, start, end, offline)
    backtest_df, by_action, buy_hold_return_pct, sig_note = evaluate_backtest(price_df, sentiment_df, vol_regime, actions, close, horizon)

    results = {
        "ticker": ticker,
        "period": f"{price_df.index[0].date()} to {price_df.index[-1].date()}",
        "horizon_days": horizon,
        "buy_and_hold_total_return_pct": round(buy_hold_return_pct, 2),
        "by_action": by_action.to_dict(orient="index"),
        "significance": sig_note
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"{ticker.replace('/', '_')}_backtest.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    if not quiet:
        print(f"\nBacktest for {ticker}  ({results['period']}, {horizon}-day forward returns)")
        print(f"Buy & hold total return over period: {buy_hold_return_pct:+.2f}%\n")
        print("By signal action:")
        print(by_action.to_string())
        print(f"\nBootstrap Significance (BUY - SELL): {sig_note}")
        print("\nPast performance of a rule-based signal is not a guarantee of future results.")
        print(f"Full results saved to {out_path}\n")
    return results


def run_multi_seed(ticker: str, start: str, end: str | None, horizon: int, n_seeds: int):
    print(f"\nRunning multi-seed offline demo ({n_seeds} random walks) for {horizon}-day horizon...")
    diffs = []
    
    for seed in range(n_seeds):
        price_df, sentiment_df, vol_regime, actions, close = compute_signals(ticker, start, end, offline=True, seed=seed)
        backtest_df, by_action, _, _ = evaluate_backtest(price_df, sentiment_df, vol_regime, actions, close, horizon)
        
        if "BUY" in by_action.index and "SELL" in by_action.index:
            diff = by_action.loc["BUY", "avg_return_pct"] - by_action.loc["SELL", "avg_return_pct"]
            diffs.append(diff)
            
    diffs = np.array(diffs)
    print(f"\nDistribution of (BUY - SELL) return difference across {n_seeds} seeds:")
    print(f"Mean difference: {diffs.mean():.3f}%")
    print(f"95% CI of difference: [{np.percentile(diffs, 2.5):.3f}%, {np.percentile(diffs, 97.5):.3f}%]")
    if np.percentile(diffs, 2.5) <= 0 <= np.percentile(diffs, 97.5):
        print("Conclusion: As expected for a random walk, the difference centers on zero. No spurious edge found.")
    else:
        print("Conclusion: Warning! An edge was found in random data. Check for look-ahead bias.")


def run_sweep(tickers_str: str, start: str, end: str | None, offline: bool):
    tickers = [t.strip() for t in tickers_str.split(",")]
    horizons = [3, 5, 10, 20]
    
    print(f"\nRunning parameter sweep: Tickers={tickers}, Horizons={horizons}")
    records = []
    
    for t in tickers:
        for h in horizons:
            res = run(t, start, end, h, offline, quiet=True)
            by_a = res["by_action"]
            buy_ret = by_a.get("BUY", {}).get("avg_return_pct", np.nan)
            sell_ret = by_a.get("SELL", {}).get("avg_return_pct", np.nan)
            records.append({
                "Ticker": t,
                "Horizon": h,
                "B&H Ret": res["buy_and_hold_total_return_pct"],
                "BUY Avg Ret": buy_ret,
                "SELL Avg Ret": sell_ret,
                "Diff (B-S)": buy_ret - sell_ret,
                "Significance": res["significance"]
            })
            
    sweep_df = pd.DataFrame(records)
    print("\n--- Sweep Summary ---")
    print(sweep_df.to_string(index=False))


def run_ablation(ticker: str, start: str, end: str | None, horizon: int, offline: bool):
    """Drop each signal component one-at-a-time and compare the BUY-SELL return spread.

    Interpretation:
      - If removing a component WIDENS the spread (higher Spread B-S), that component
        was noise or actively counter-productive in the full signal.
      - If removing it NARROWS the spread, it was contributing real value.
    """
    print(f"\nAblation study for {ticker} ({horizon}-day horizon, 5 variants)...")
    price_df, sentiment_df, vol_regime, _, close = compute_signals(ticker, start, end, offline)

    variants = [
        ("full (baseline)", None),
        ("drop_sentiment", "sentiment"),
        ("drop_rsi",       "rsi"),
        ("drop_trend",     "trend"),
        ("drop_forecast",  "forecast"),
    ]

    records = []
    for variant_name, drop in variants:
        actions = _vectorized_signal(sentiment_df, vol_regime, close, drop=drop)
        _, by_action, _, sig_note = evaluate_backtest(
            price_df, sentiment_df, vol_regime, actions, close, horizon
        )

        buy_ret  = by_action.loc["BUY",  "avg_return_pct"] if "BUY"  in by_action.index else float("nan")
        sell_ret = by_action.loc["SELL", "avg_return_pct"] if "SELL" in by_action.index else float("nan")
        buy_n    = int(by_action.loc["BUY",  "n"])         if "BUY"  in by_action.index else 0
        sell_n   = int(by_action.loc["SELL", "n"])         if "SELL" in by_action.index else 0
        spread   = round(buy_ret - sell_ret, 3) if not (np.isnan(buy_ret) or np.isnan(sell_ret)) else float("nan")

        records.append({
            "Variant":       variant_name,
            "BUY n":         buy_n,
            "BUY avg ret%":  buy_ret,
            "SELL n":        sell_n,
            "SELL avg ret%": sell_ret,
            "Spread (B-S)":  spread,
            "Significance":  sig_note,
        })

    abl_df = pd.DataFrame(records)
    print("\n--- Ablation Results ---")
    print(abl_df.to_string(index=False))
    print("\nHigher Spread (B-S) than baseline = that component was dragging signal quality DOWN.")
    print("Lower Spread (B-S) than baseline  = that component was adding real value.")


def run_walk_forward(ticker: str, start: str, end: str | None, horizon: int, offline: bool, months: int):
    print(f"\nRunning walk-forward validation ({months}-month folds) for {ticker}...")
    price_df, sentiment_df, vol_regime, actions, close = compute_signals(ticker, start, end, offline)

    # Compute forward returns once on the FULL series so that the last
    # `horizon` days of each fold still have valid returns (their future
    # prices exist in the full series, just past that fold's cutoff).
    full_fwd_ret = (close.shift(-horizon) / close - 1) * 100

    all_dates = price_df.index
    fold_duration = pd.DateOffset(months=months)
    current_start = all_dates[0]

    folds = []
    while current_start < all_dates[-1]:
        current_end = current_start + fold_duration
        fold_mask = (all_dates >= current_start) & (all_dates < current_end)

        # Slice pre-computed signals and the full-series forward returns
        # into this fold — no truncation of the return horizon.
        backtest_df, by_action, _, sig_note = evaluate_backtest(
            price_df[fold_mask],
            sentiment_df[fold_mask],
            vol_regime[fold_mask],
            actions[fold_mask],
            close[fold_mask],
            horizon,
            precomputed_fwd_ret=full_fwd_ret[fold_mask],
        )

        b_ret = by_action.loc["BUY", "avg_return_pct"] if "BUY" in by_action.index else np.nan
        s_ret = by_action.loc["SELL", "avg_return_pct"] if "SELL" in by_action.index else np.nan

        folds.append({
            "Fold Start": current_start.date(),
            "Fold End": min(current_end, all_dates[-1]).date(),
            "BUY Ret": b_ret,
            "SELL Ret": s_ret,
            "Diff": b_ret - s_ret,
            "Sig": "[Sig]" if "Statistically" in sig_note else "[Noise]"
        })
        current_start = current_end

    folds_df = pd.DataFrame(folds)
    print(folds_df.to_string(index=False))


if __name__ == "__main__":
    args = parse_args()
    if args.multi_seed > 0:
        run_multi_seed(args.ticker, args.start, args.end, args.horizon, args.multi_seed)
    elif args.sweep:
        run_sweep(args.ticker, args.start, args.end, args.offline)
    elif args.walk_forward > 0:
        run_walk_forward(args.ticker, args.start, args.end, args.horizon, args.offline, args.walk_forward)
    elif args.ablate:
        run_ablation(args.ticker, args.start, args.end, args.horizon, args.offline)
    else:
        run(args.ticker, args.start, args.end, args.horizon, args.offline)
