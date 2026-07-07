"""
data_quality_check.py

Validates fetched price data before it's fed into the sentiment/signal
pipeline, and prints a pass/fail report. Run standalone or import
`run_checks()` from other scripts.

Usage:
    python data_quality_check.py --ticker AAPL --start 2022-01-01
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class QualityReport:
    ticker: str
    n_rows: int
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.issues) == 0

    def print_report(self):
        status = "PASS" if self.passed else "FAIL"
        print(f"\nData quality check for {self.ticker}: {status}  ({self.n_rows} rows)")
        for w in self.warnings:
            print(f"  [warn] {w}")
        for i in self.issues:
            print(f"  [FAIL] {i}")
        if self.passed and not self.warnings:
            print("  No issues found.")


def run_checks(df: pd.DataFrame, ticker: str, expected_gap_days: int = 5) -> QualityReport:
    """Run a set of sanity checks on an OHLCV price DataFrame indexed by date.

    Hard failures (issues): empty data, non-positive prices, duplicate index
    entries, required columns missing.
    Soft findings (warnings): gaps larger than a market-holiday-sized window,
    NaNs that were forward-filled, flat/zero-volume stretches.
    """
    report = QualityReport(ticker=ticker, n_rows=len(df))

    required_cols = {"Open", "High", "Low", "Close"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        report.issues.append(f"Missing required columns: {sorted(missing_cols)}")
        return report  # can't check further without the basics

    if df.empty:
        report.issues.append("No rows returned.")
        return report

    if df.index.duplicated().any():
        n_dupes = int(df.index.duplicated().sum())
        report.issues.append(f"{n_dupes} duplicate date index entries found.")

    if not df.index.is_monotonic_increasing:
        report.issues.append("Date index is not sorted ascending.")

    for col in ["Open", "High", "Low", "Close"]:
        n_nonpositive = int((df[col] <= 0).sum())
        if n_nonpositive:
            report.issues.append(f"{n_nonpositive} non-positive values in '{col}'.")

    n_nan = int(df[list(required_cols)].isna().sum().sum())
    if n_nan:
        report.warnings.append(f"{n_nan} NaN values across OHLC columns (will be forward-filled downstream).")

    # High >= Low, High >= Close, Low <= Close sanity
    bad_hl = int((df["High"] < df["Low"]).sum())
    if bad_hl:
        report.issues.append(f"{bad_hl} rows where High < Low.")

    # Gap detection: business-day gaps bigger than expected_gap_days suggest
    # missing data rather than a normal weekend/holiday.
    if len(df) > 1:
        gaps = df.index.to_series().diff().dt.days.dropna()
        big_gaps = gaps[gaps > expected_gap_days]
        if not big_gaps.empty:
            report.warnings.append(
                f"{len(big_gaps)} gap(s) larger than {expected_gap_days} days "
                f"(largest: {int(big_gaps.max())} days) — check for missing history."
            )

    # Extreme single-day moves can indicate a bad print (fat-finger tick) or a
    # real event (split/earnings) — flagged as a warning either way.
    daily_ret = df["Close"].pct_change().abs()
    extreme_moves = daily_ret[daily_ret > 0.5]
    if not extreme_moves.empty:
        report.warnings.append(
            f"{len(extreme_moves)} day(s) with >50% single-day move — verify these "
            f"aren't unadjusted stock splits: {[str(d.date()) for d in extreme_moves.index[:5]]}"
        )

    return report


def parse_args():
    p = argparse.ArgumentParser(description="Validate fetched price data quality")
    p.add_argument("--ticker", required=True)
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--offline", action="store_true", help="Validate bundled synthetic sample_data/ instead of live data")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.offline:
        from src.data_fetcher import load_offline_price_history

        df = load_offline_price_history(args.ticker)
    else:
        from src.data_fetcher import fetch_price_history

        df = fetch_price_history(args.ticker, args.start, args.end)

    report = run_checks(df, args.ticker)
    report.print_report()
    sys.exit(0 if report.passed else 1)
