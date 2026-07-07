# Sample Analysis Report (offline demo run, synthetic data)

This is a worked example of the tool's output, generated with:
```
python main.py --ticker AAPL --offline
python main.py --ticker BTC-USD --offline
python backtest.py --ticker AAPL --offline
python backtest.py --ticker BTC-USD --offline
```

⚠️ **The underlying prices here are synthetic** (`sample_data/`, random-walk
generated), used only so this report — and the repo generally — can be
produced and reviewed without live network access. Re-run the same commands
without `--offline` on a real ticker to get a report grounded in real data;
the numbers below illustrate the *shape* of the output, not real market
conclusions about AAPL or BTC.

## Snapshot signal (as of the last bar in the sample data, 2024-06-28)

| Ticker | Sentiment | RSI | Trend score | Vol. regime | Forecast (5d) | Signal | Confidence |
|---|---|---|---|---|---|---|---|
| AAPL | Greed (73.3/100) | 45.9 | 48.7 | low | -0.06% (flat) | **HOLD** | 20% |
| BTC-USD | Fear (35.6/100) | 48.8 | 47.6 | high | +1.58% (up) | **BUY** | 25% |

Both signals came with low confidence, which is the expected behavior when
only one or two of the four rule components (sentiment / RSI / trend /
forecast) actually line up — the engine is designed to say "weak lean," not
force a strong call out of mixed evidence. 
*Note: Confidence = fraction of the 4 rule components in agreement, not a calibrated probability of correctness.*

## Backtest: 5-day forward returns, 2022-01-03 to 2024-06-28

**AAPL (synthetic):** buy & hold over the full period: **-22.93%**

| Signal action | n | Avg 5d fwd return | Win rate | n (Non-overlap) | Avg fwd ret (Non-overlap) | Win rate (Non-overlap) |
|---|---|---|---|---|---|---|
| BUY | 86 | -0.54% | 45.3% [35%, 56%] | 31 | -1.07% | 45.2% [29%, 62%] |
| HOLD | 507 | -0.14% | 46.7% [42%, 51%] | 116 | -0.17% | 44.0% [35%, 53%] |
| SELL | 52 | 0.40% | 61.5% [48%, 74%] | 19 | 1.00% | 84.2% [62%, 94%] |

*Bootstrap Significance (BUY - SELL): [Statistically significant, 95% CI: -3.94% to -0.04%]*

**BTC-USD (synthetic):** buy & hold over the full period: **-29.93%**

| Signal action | n | Avg 5d fwd return | Win rate | n (Non-overlap) | Avg fwd ret (Non-overlap) | Win rate (Non-overlap) |
|---|---|---|---|---|---|---|
| BUY | 66 | -0.66% | 47.0% [35%, 59%] | 22 | 1.28% | 50.0% [31%, 69%] |
| HOLD | 494 | 0.13% | 48.4% [44%, 53%] | 115 | 0.02% | 53.0% [44%, 62%] |
| SELL | 85 | -0.82% | 40.0% [30%, 51%] | 32 | -0.47% | 40.6% [26%, 58%] |

*Bootstrap Significance (BUY - SELL): [Not distinguishable from noise]*

## How to read this (important)

On this particular synthetic random-walk sample, the signal did **not**
outperform — SELL days actually had better forward returns than BUY days on
AAPL, for example. That's a real and useful finding to report honestly,
because:

1. **The sample data is a pure random walk.** Fear/greed and momentum
   patterns in a random walk carry no real predictive signal by
   construction, so a null/mixed result here is exactly what should happen —
   it's a sanity check on the backtest code, not evidence about the
   strategy.
2. On **real market data**, sentiment-contrarian and trend-following effects
   are well documented but modest and regime-dependent; a real backtest
   commonly shows thin, inconsistent edges too, especially over a single
   ~2.5 year window and a 5-day horizon.
3. This is exactly why `backtest.py` exists — to make the "does this
   actually work" question answerable with numbers instead of asserted, and
   to make it easy to rerun on real data, other horizons, and other tickers
   before trusting the signal with money.

**Recommended before relying on this for anything real:** rerun `backtest.py`
on real historical data for your ticker(s) of interest, across a few
horizons (3/5/10 days) and a longer window, and treat a persistently
positive, statistically meaningful edge — not a single run — as the bar for
credibility.
