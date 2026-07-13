# Experimental Findings

Results from systematic testing of the signal engine across 4 tickers (AAPL, TSLA, MSFT, BTC-USD), 4 horizons (3/5/10/20-day), component ablation, and ML classification. All tests used real Yahoo Finance data from 2021–2026.

## 1. Component Ablation — The Forecast Proxy Was Noise

The ablation study systematically removed each of the 4 signal components one at a time, then compared the BUY-SELL return spread against the full (baseline) signal.

### AAPL (5-day horizon)

| Variant | BUY avg ret | SELL avg ret | Spread (B-S) | vs Baseline |
|---|---|---|---|---|
| full (baseline) | +0.67% | +0.33% | +0.34 | — |
| drop sentiment | +0.62% | +1.69% | -1.07 | ❌ Much worse — sentiment adds real value |
| drop RSI | +0.08% | +0.21% | -0.13 | ❌ Worse — RSI adds value |
| drop trend | +0.74% | +0.32% | +0.42 | ≈ Neutral |
| **drop forecast** | **+1.70%** | **+0.18%** | **+1.52** | ✅ **4.5× better spread** |

**Finding:** The trailing-5d-return forecast proxy was actively dragging the signal down. Removing it increased the BUY avg return from +0.67% to +1.70% and more than quadrupled the BUY-SELL spread.

**Action taken:** Forecast component removed from `signal_engine.py`. The ARIMA forecast is still computed and shown in reports for informational context, but no longer contributes to the BUY/HOLD/SELL scoring.

### BTC-USD (5-day horizon)

| Variant | BUY avg ret | SELL avg ret | Spread (B-S) | Significant? |
|---|---|---|---|---|
| full (baseline) | -0.74% | +0.39% | -1.13 | ❌ |
| drop sentiment | -2.10% | -0.90% | -1.20 | ❌ |
| drop RSI | -0.56% | +0.61% | -1.17 | ✅ Only significant result |
| drop trend | -0.40% | +0.53% | -0.93 | ❌ |
| drop forecast | +0.39% | +1.50% | -1.11 | ❌ |

**Finding:** The signal is fundamentally inverted for crypto. The contrarian logic ("buy when everyone's scared") doesn't translate from equities to crypto. Removing individual components doesn't fix this — the architecture itself needs crypto-specific calibration.

---

## 2. Horizon Sweep — Signal Behavior at Different Time Scales

BUY-SELL avg return spread across all tickers and horizons:

| Ticker | 3-day | 5-day | 10-day | 20-day |
|---|---|---|---|---|
| AAPL | +0.43 | +0.34 | -0.06 | +0.71 |
| TSLA | +0.03 | -0.03 | **+1.89** | **+5.77** |
| MSFT | -0.12 | -0.40 | -0.53 | -0.92 |
| BTC-USD | -0.40 | -1.13 | -1.66 | -1.77 |

*None reached statistical significance at 95% CI.*

**Findings:**
- **TSLA** is the only ticker where longer horizons look promising. The 10/20-day spreads are the largest in the entire study — suggesting the sentiment signal captures a slow mean-reversion effect in high-volatility stocks.
- **MSFT** is inverted at every horizon — the signal is reliably backwards for this ticker.
- **BTC-USD** gets progressively worse at longer horizons — further evidence that equity-calibrated contrarianism fails for crypto.

---

## 3. ML Classifier — Does Training Help?

Trained LogisticRegression and RandomForest on pre-2023 data, tested on 2023-present. The same features used by the rule-based signal (sentiment, RSI, trend, momentum, volatility, trailing 5d return) served as inputs.

### Accuracy vs Majority-Class Baseline

| Ticker | Test up-fraction | LR accuracy (non-overlapping) | RF accuracy (non-overlapping) |
|---|---|---|---|
| TSLA | 50.4% | 47.7% ❌ (below baseline) | 51.7% ≈ baseline |
| MSFT | 57.8% | 55.1% ≈ baseline | 55.7% ≈ baseline |
| BTC-USD | 52.7% | 49.4% ❌ (below baseline) | 54.1% ≈ baseline |

**Finding:** No model beats the majority-class baseline by a meaningful margin. With only ~400 training rows per ticker, the models are fundamentally data-limited. LR on TSLA and BTC actually performed *worse* than always predicting "up."

### ML-BUY vs Rule-BUY (non-overlapping, test period)

| Ticker | ML-BUY avg ret (RF) | Rule-BUY avg ret | ML better? | Significant? |
|---|---|---|---|---|
| TSLA | +0.201% | +2.758% | ❌ Rule wins | ❌ |
| MSFT | +0.513% | +0.259% | ✅ ML +0.25% | ❌ |
| BTC-USD | +0.842% | -0.088% | ✅ ML +0.93% | ❌ |

**Finding:** The ML models improve over the rule-based signal on MSFT and BTC-USD, but no improvement passes the bootstrap significance test. The rule-based signal actually outperforms ML on TSLA — likely because the rule engine's simple contrarian logic captures TSLA's mean-reversion pattern better than a trained model with insufficient data.

### Feature Rankings

Both LR coefficients and RF importances agree on key findings:
- **RSI (strength_score)** is consistently the most important feature across equity tickers
- **Trailing 5d return** ranks lowest in RF importance, consistent with the ablation finding
- **Sentiment score** receives a negative LR coefficient for BTC-USD, confirming that contrarian sentiment logic is backwards for crypto

---

## 4. TSLA Deep-Dive — Walk-Forward at 10/20-Day Horizon

The horizon sweep showed TSLA had the largest BUY-SELL spreads at 10d (+1.89) and 20d (+5.77). Walk-forward validation tests whether this holds consistently across time, or is concentrated in one lucky period.

### Walk-Forward Results (6-month folds)

**10-day horizon:**

| Fold | BUY Ret | SELL Ret | Diff | Significant? |
|---|---|---|---|---|
| 2021 H1 | -8.95% | -3.82% | -5.13 | ❌ Noise |
| 2022 H2 | -2.34% | -19.20% | **+16.86** | ✅ Sig |
| 2023 H1 | +6.40% | +10.61% | -4.21 | ❌ Noise |
| 2023 H2 | +4.79% | -3.33% | **+8.12** | ✅ Sig |
| 2024 H1 | +3.53% | +10.29% | -6.76 | ✅ Sig (inverted!) |
| 2026 H1 | +3.03% | -0.56% | **+3.59** | ✅ Sig |

**20-day horizon:**

| Fold | BUY Ret | SELL Ret | Diff | Significant? |
|---|---|---|---|---|
| 2022 H2 | -11.70% | -28.68% | **+16.98** | ✅ Sig |
| 2023 H1 | +7.75% | +15.72% | -7.97 | ❌ Noise |
| 2023 H2 | +14.39% | -3.79% | **+18.18** | ❌ Noise |
| 2026 H1 | -0.45% | -11.06% | **+10.61** | ✅ Sig |

**Finding:** The signal is **not consistent across folds.** At 10-day:
- 3 folds show a positive BUY-SELL spread (2022H2, 2023H2, 2026H1)
- 2 folds show an inverted spread (2021H1, 2024H1)
- The large positive numbers come from extreme bear-market folds (2022H2: SELL avg was -19.2%) — the signal's "edge" is really just "BUY lost less during crashes," not "BUY made more in normal markets"

### Full Backtest — After Forecast Removal

| Horizon | BUY avg ret | SELL avg ret | Spread | BUY win rate |
|---|---|---|---|---|
| 10-day | +0.66% | **+4.25%** | **-3.59** (inverted!) | 56.3% |
| 20-day | **-1.03%** | +3.95% | **-4.98** (inverted!) | 42.3% |

**Critical finding:** After removing the forecast proxy, TSLA's 10/20-day numbers **flipped negative.** The earlier +5.77 sweep result was from the version *with* the forecast component. The forecast was adding noise for AAPL but happened to help TSLA at longer horizons — a classic case of conflicting signals across tickers.

### ML Classifier at 10/20-Day Horizons

| Horizon | Model | Non-overlap acc | Majority baseline | ML-BUY avg ret | Rule-BUY avg ret |
|---|---|---|---|---|---|
| 10d | LR | 48.9% | 53.4% | +3.309% | +4.058% |
| 10d | RF | 44.3% | 53.4% | +2.377% | +4.058% |
| 20d | LR | 54.5% | 56.8% | **+6.235%** | +3.770% |
| 20d | RF | 54.5% | 56.8% | +4.144% | +3.770% |

At 20-day, the LR model's BUY picks averaged **+6.235%** vs the rule's +3.770% — but with only 34 non-overlapping samples, this doesn't pass the bootstrap test. The LR model's strongest feature at 20d was **RSI (strength_score)** with a coefficient of +0.89, far above all others.

### TSLA Verdict

The walk-forward kills the TSLA 10/20-day lead as a reliable signal:
- The aggregate sweep number was dominated by extreme bear-market behavior (BUY lost less during crashes)
- After removing the forecast component (which was correct for AAPL), TSLA's spread flips negative
- This is the classic multi-ticker calibration problem — what helps one ticker hurts another

---

## Summary

| Question | Answer |
|---|---|
| Does the signal produce actionable signals? | Yes, it generates BUY/HOLD/SELL consistently |
| Does it have a proven edge? | Not yet — no result reaches 95% statistical significance |
| Which components matter? | Sentiment + RSI carry the weight; the forecast proxy was noise (removed) |
| Does ML help? | Not with current data volume (~400 training rows per ticker) |
| Does it work for crypto? | No — the equity-calibrated contrarian logic is inverted for crypto |
| Most promising lead? | TSLA at 10-20 day horizon shows the largest (though still not significant) spread |

---

## Methodology Notes

- All backtests use **non-overlapping** forward returns to avoid autocorrelation bias
- Bootstrap significance uses 1000 iterations at 95% CI on non-overlapping samples
- ML classifier uses a strict **date-based train/test split** (train ≤ 2022, test ≥ 2023) — never random split
- **Majority-class baseline** is always reported alongside ML accuracy to control for market drift
- Per-class **precision/recall** and **confusion matrices** are reported to catch "always predict up" failure modes
