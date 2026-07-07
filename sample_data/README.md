# Sample data (SYNTHETIC — not real market history)

These CSVs are randomly generated (geometric random walk) so the project can
be demoed and tested (`--offline` flag / `pytest`) without network access or
API keys. They are **not** real AAPL or BTC prices and should never be used
to draw real conclusions about those assets — only to exercise the code.

- `AAPL_sample.csv`, `BTC-USD_sample.csv` — synthetic OHLCV price history
- `crypto_fear_greed_sample.csv` — synthetic Fear & Greed index history,
  shaped like the real Alternative.me feed (date, fng_value, fng_label)

Regenerate with a different seed any time — see the snippet in the main
README's "Offline / demo mode" section.
