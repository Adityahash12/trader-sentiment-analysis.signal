"""
train_classifier.py

Trains binary classifiers (LogisticRegression, RandomForestClassifier) on the
same features already computed by the rule-based signal pipeline, with a strict
time-based train/test split to avoid data leakage.

  Train period: start → 2022-12-31
  Test period:  2023-01-01 → end

Features:
  sentiment_score, strength_score (RSI), trend_score, momentum_score,
  volatility_score  — all from sentiment_engine.py
  trailing_5d_return — same trailing-5d-return proxy used in backtest.py

Target:
  Binary: 1 if forward price return > 0 over `horizon` days, else 0.

Key design choices (to avoid common ML-on-finance pitfalls):
  1. Strict date split — never random split.
  2. Non-overlapping evaluation: metrics on a greedy stride of `horizon` days
     so consecutive rows don't share the same return window. Replicates
     backtest.py's existing n_nonov logic.
  3. Majority-class baseline always shown alongside model accuracy, so
     "62% accuracy" on a 60% up-market reads very differently.
  4. Per-class precision/recall + confusion matrix — catches the
     "always predict UP" failure mode directly.
  5. Bootstrap significance test on ML-BUY vs rule-BUY forward returns,
     using the same bootstrap_diff() function from backtest.py.

Usage:
    python train_classifier.py --ticker AAPL --start 2021-01-01 --horizon 5
    python train_classifier.py --ticker AAPL,TSLA,MSFT,BTC-USD --start 2021-01-01
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from backtest import bootstrap_diff, compute_signals

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FEATURES = [
    "sentiment_score",
    "strength_score",      # RSI
    "trend_score",
    "momentum_score",
    "volatility_score",
    "trailing_5d_return",  # vectorized forecast proxy, same as backtest.py
]

TRAIN_END  = "2022-12-31"
TEST_START = "2023-01-01"

OUTPUT_DIR = Path("outputs")


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

def build_dataset(ticker: str, start: str, end: str | None, offline: bool, horizon: int) -> pd.DataFrame:
    """Fetch data, compute features, and attach forward-return labels."""
    price_df, sentiment_df, vol_regime, rule_actions, close = compute_signals(
        ticker, start, end, offline
    )

    df = sentiment_df.copy()
    df["trailing_5d_return"] = close.pct_change(5) * 100
    df["forward_return_pct"] = (close.shift(-horizon) / close - 1) * 100
    df["label"]              = (df["forward_return_pct"] > 0).astype(int)
    df["rule_action"]        = rule_actions
    df["row_num"]            = np.arange(len(df))  # global position for non-overlap stride

    return df.dropna(subset=FEATURES + ["label", "forward_return_pct"])


# ---------------------------------------------------------------------------
# Non-overlapping utilities (mirrors backtest.py's _nonoverlap_returns logic)
# ---------------------------------------------------------------------------

def _nonov_mask(df: pd.DataFrame, horizon: int) -> np.ndarray:
    """Greedy boolean mask: keep a row only if >= horizon rows after last kept row."""
    mask = np.zeros(len(df), dtype=bool)
    last_kept = -9999
    for i, rn in enumerate(df["row_num"].values):
        if rn >= last_kept + horizon:
            mask[i] = True
            last_kept = rn
    return mask


def _nonov_returns(df: pd.DataFrame, horizon: int, action_col: str, action_val) -> np.ndarray:
    """Forward returns for rows where action_col == action_val, de-overlapped."""
    sub = df[df[action_col] == action_val].copy()
    if len(sub) == 0:
        return np.array([])
    return sub[_nonov_mask(sub, horizon)]["forward_return_pct"].values


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def _evaluate_model(
    model,
    model_name: str,
    X_test: np.ndarray,
    test_df: pd.DataFrame,
    horizon: int,
) -> dict:
    preds = model.predict(X_test)
    df = test_df.copy()
    df["ml_pred"] = preds

    # Class balance
    up_fraction       = df["label"].mean()
    majority_baseline = max(up_fraction, 1 - up_fraction)

    # All-sample accuracy (overlapping — context only)
    all_acc = accuracy_score(df["label"], preds)

    # Non-overlapping accuracy (the real signal to care about)
    nonov_idx = _nonov_mask(df, horizon)
    nonov_df  = df.iloc[nonov_idx]
    nonov_acc = accuracy_score(nonov_df["label"], nonov_df["ml_pred"])
    nonov_maj = max(nonov_df["label"].mean(), 1 - nonov_df["label"].mean())

    # Per-class precision/recall + confusion matrix
    cr = classification_report(df["label"], preds, target_names=["DOWN", "UP"], output_dict=True)
    cm = confusion_matrix(df["label"], preds)

    # Simulated backtest: ML-BUY (pred=1) vs rule-BUY, non-overlapping
    ml_buy_rets   = _nonov_returns(df, horizon, "ml_pred",     1)
    rule_buy_rets = _nonov_returns(df, horizon, "rule_action", "BUY")

    ml_avg   = float(ml_buy_rets.mean())            if len(ml_buy_rets)   > 0 else float("nan")
    rule_avg = float(rule_buy_rets.mean())           if len(rule_buy_rets) > 0 else float("nan")
    ml_wr    = float((ml_buy_rets > 0).mean() * 100)   if len(ml_buy_rets)   > 0 else float("nan")
    rule_wr  = float((rule_buy_rets > 0).mean() * 100) if len(rule_buy_rets) > 0 else float("nan")

    # Bootstrap significance: ML-BUY avg ret vs rule-BUY avg ret
    sig = bootstrap_diff(ml_buy_rets, rule_buy_rets)

    # Feature importances or LR coefficients
    if hasattr(model, "feature_importances_"):
        feat_imp = dict(zip(FEATURES, model.feature_importances_))
    elif hasattr(model, "coef_"):
        feat_imp = dict(zip(FEATURES, model.coef_[0]))
    else:
        feat_imp = {}

    return {
        "model":                       model_name,
        "test_size":                   len(df),
        "nonov_test_size":             int(nonov_idx.sum()),
        # Class balance
        "up_fraction_pct":             round(up_fraction * 100, 1),
        "majority_baseline_pct":       round(majority_baseline * 100, 1),
        # Accuracy
        "all_sample_accuracy_pct":     round(all_acc * 100, 1),
        "nonov_accuracy_pct":          round(nonov_acc * 100, 1),
        "nonov_majority_baseline_pct": round(nonov_maj * 100, 1),
        # Per-class
        "precision_up":                round(cr["UP"]["precision"],   3),
        "recall_up":                   round(cr["UP"]["recall"],      3),
        "precision_down":              round(cr["DOWN"]["precision"], 3),
        "recall_down":                 round(cr["DOWN"]["recall"],    3),
        "confusion_matrix":            cm.tolist(),
        # Simulated backtest
        "ml_buy_n_nonov":              len(ml_buy_rets),
        "ml_buy_avg_ret_pct":          round(ml_avg,  3) if not np.isnan(ml_avg)  else None,
        "ml_buy_win_rate_pct":         round(ml_wr,   1) if not np.isnan(ml_wr)   else None,
        "rule_buy_n_nonov":            len(rule_buy_rets),
        "rule_buy_avg_ret_pct":        round(rule_avg, 3) if not np.isnan(rule_avg) else None,
        "rule_buy_win_rate_pct":       round(rule_wr,  1) if not np.isnan(rule_wr)  else None,
        # Significance
        "bootstrap_ml_vs_rule_buy":    sig,
        # Feature weights
        "feature_importances":         {k: round(float(v), 4) for k, v in feat_imp.items()},
    }


def _print_model_results(res: dict) -> None:
    sep = "-" * 62
    print(f"\n{sep}")
    print(f"  {res['model']}")
    print(sep)

    print(f"Test-period up-fraction:          {res['up_fraction_pct']}%")
    print(f"Majority-class baseline:          {res['majority_baseline_pct']}%")
    print()
    print(f"All-sample accuracy:              {res['all_sample_accuracy_pct']}%"
          f"  (n={res['test_size']}, overlapping windows — context only)")
    print(f"Non-overlapping accuracy:         {res['nonov_accuracy_pct']}%"
          f"  (n={res['nonov_test_size']}, majority={res['nonov_majority_baseline_pct']}%)")

    print(f"\nPer-class breakdown (all samples):")
    print(f"  UP   — precision: {res['precision_up']:.3f}   recall: {res['recall_up']:.3f}")
    print(f"  DOWN — precision: {res['precision_down']:.3f}   recall: {res['recall_down']:.3f}")

    cm = res["confusion_matrix"]
    print(f"\nConfusion matrix (rows=actual, cols=predicted):")
    print(f"               pred DOWN   pred UP")
    print(f"  actual DOWN:  {cm[0][0]:7d}  {cm[0][1]:7d}")
    print(f"  actual UP:    {cm[1][0]:7d}  {cm[1][1]:7d}")

    def _fmt(v):
        return f"{v:+.3f}%" if v is not None else "  n/a"

    print(f"\nSimulated backtest — test period, non-overlapping:")
    print(f"  ML   BUY: n={res['ml_buy_n_nonov']:4d}  "
          f"avg_ret={_fmt(res['ml_buy_avg_ret_pct'])}  "
          f"win_rate={res['ml_buy_win_rate_pct'] or 'n/a'}%")
    print(f"  Rule BUY: n={res['rule_buy_n_nonov']:4d}  "
          f"avg_ret={_fmt(res['rule_buy_avg_ret_pct'])}  "
          f"win_rate={res['rule_buy_win_rate_pct'] or 'n/a'}%")
    print(f"  Bootstrap significance (ML-BUY vs Rule-BUY): {res['bootstrap_ml_vs_rule_buy']}")

    if res["feature_importances"]:
        ranked = sorted(res["feature_importances"].items(), key=lambda x: abs(x[1]), reverse=True)
        print(f"\nFeature importances / coefficients (ranked by |value|):")
        for feat, val in ranked:
            bar = "█" * max(1, int(abs(val) * 30))
            print(f"  {feat:25s}  {val:+.4f}  {bar}")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(ticker: str, start: str, end: str | None, horizon: int, offline: bool) -> dict:
    print(f"\n{'='*62}")
    print(f"  ML Classifier: {ticker}  |  horizon={horizon}d")
    print(f"  Train: {start} → {TRAIN_END}   |   Test: {TEST_START} → {end or 'today'}")
    print(f"{'='*62}")

    df = build_dataset(ticker, start, end, offline, horizon)

    train_df = df[df.index < TEST_START]
    test_df  = df[df.index >= TEST_START]

    if len(train_df) < 50:
        print(f"[warn] Only {len(train_df)} training rows for {ticker} — skipping.")
        return {}
    if len(test_df) < 20:
        print(f"[warn] Only {len(test_df)} test rows for {ticker} — skipping.")
        return {}

    X_train = train_df[FEATURES].values
    y_train = train_df["label"].values
    X_test  = test_df[FEATURES].values
    y_test  = test_df["label"].values

    print(f"\nTrain: {len(train_df)} rows  |  train up-fraction: {y_train.mean()*100:.1f}%")
    print(f"Test:  {len(test_df)} rows  |  test  up-fraction: {y_test.mean()*100:.1f}%")

    # LR needs scaled features; RF does not
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = [
        (
            LogisticRegression(max_iter=500, random_state=42),
            "LogisticRegression",
            X_train_s, X_test_s,
        ),
        (
            RandomForestClassifier(
                n_estimators=200, max_depth=4, random_state=42, class_weight="balanced"
            ),
            "RandomForest",
            X_train, X_test,
        ),
    ]

    results: dict = {
        "ticker":       ticker,
        "horizon_days": horizon,
        "train_period": f"{start} → {TRAIN_END}",
        "test_period":  f"{TEST_START} → {end or 'today'}",
        "train_rows":   len(train_df),
        "test_rows":    len(test_df),
        "models":       {},
    }

    for model, name, X_tr, X_te in models:
        model.fit(X_tr, y_train)
        res = _evaluate_model(model, name, X_te, test_df, horizon)
        results["models"][name] = res
        _print_model_results(res)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"{ticker.replace('/', '_')}_classifier_h{horizon}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nFull results → {out_path}\n")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Train and evaluate ML classifiers on the sentiment feature set"
    )
    p.add_argument("--ticker",  required=True, help="Ticker or comma-separated list")
    p.add_argument("--start",   default="2021-01-01")
    p.add_argument("--end",     default=None)
    p.add_argument("--horizon", type=int, default=5,
                   help="Forward-return horizon in trading days")
    p.add_argument("--offline", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    tickers = [t.strip() for t in args.ticker.split(",")]
    for ticker in tickers:
        run(ticker, args.start, args.end, args.horizon, args.offline)
