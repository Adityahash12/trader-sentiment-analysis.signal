# Stock Sentiment Signal Engine

A rule-based trading signal generator that combines sentiment analysis, technical indicators, and time-series forecasting into actionable BUY/HOLD/SELL signals — with a full backtesting framework to honestly evaluate whether the signals actually work.

## What It Does

1. **Sentiment Engine** — Builds a 0–100 Fear & Greed score from four components: momentum vs. 125-day MA, RSI, volatility percentile (or VIX/crypto Fear & Greed), and 20-session slope.
2. **Signal Engine** — Combines sentiment, RSI, and trend into a point-based BUY/HOLD/SELL signal with confidence scoring. *(The forecast component was removed after ablation testing showed it actively degraded signal quality — see FINDINGS.md.)*
3. **Backtest Framework** — Evaluates signal quality against forward returns with non-overlapping windows, bootstrap significance testing, horizon sweeps, walk-forward validation, and component ablation.
4. **ML Classifier** — Trains LogisticRegression and RandomForest on the same feature set, with strict time-split (train ≤2022, test ≥2023), majority-class baseline reporting, and per-class precision/recall.
5. **GenAI Commentary** — A local Hugging Face LLM (Qwen2.5-0.5B-Instruct) generates plain-English summaries of the signal. The LLM does **not** influence the BUY/HOLD/SELL decision — it only narrates it.

## Quick Start

```bash
pip install -r requirements.txt

# Generate a signal for a ticker
python main.py --ticker AAPL

# With GenAI commentary (first run downloads ~1GB model)
python main.py --ticker AAPL --genai

# Offline mode (synthetic data, no network)
python main.py --ticker AAPL --offline
```

## Backtesting

```bash
# Basic backtest
python backtest.py --ticker AAPL --start 2021-01-01

# Horizon sweep (3, 5, 10, 20-day)
python backtest.py --ticker AAPL,TSLA,MSFT,BTC-USD --sweep --start 2021-01-01

# Component ablation (which features help vs hurt?)
python backtest.py --ticker AAPL --ablate --start 2021-01-01

# Walk-forward validation (6-month rolling folds)
python backtest.py --ticker AAPL --walk-forward 6 --start 2021-01-01
```

## ML Classifier

```bash
# Train and evaluate on real data
python train_classifier.py --ticker AAPL --start 2021-01-01 --horizon 5

# Multiple tickers
python train_classifier.py --ticker AAPL,TSLA,MSFT,BTC-USD --start 2021-01-01
```

## Current Status (Honest Assessment)

| Component | Status |
|---|---|
| Data pipeline (price, VIX, crypto F&G) | ✅ Working |
| Sentiment engine (0–100 Fear & Greed) | ✅ Working |
| Rule-based signal (sentiment + RSI + trend) | ✅ Working, improved after ablation |
| Backtest framework | ✅ Working, real data tested |
| ML classifier (LR + RF) | ✅ Working, does not yet beat baseline |
| GenAI commentary (local, offline) | ✅ Working, no API keys needed |
| Statistically proven edge | ❌ Not yet demonstrated |

See [FINDINGS.md](FINDINGS.md) for the full experimental results and honest interpretation.

## GenAI

This project uses GenAI via a **local** Hugging Face model (`Qwen/Qwen2.5-0.5B-Instruct`). No cloud API keys are required. The model runs entirely on your machine after the initial weight download.

The GenAI layer is deliberately separated from the signal logic — the LLM generates commentary *about* the signal, it does not *produce* the signal. This keeps the system auditable.

## Requirements

- Python 3.10+
- See `requirements.txt` for dependencies
- ~1GB disk space for the local LLM (downloaded on first `--genai` run)

## Disclaimer

This is an educational project. The signals have not been proven to produce a statistically significant edge on real market data. Do not use this for actual trading decisions.