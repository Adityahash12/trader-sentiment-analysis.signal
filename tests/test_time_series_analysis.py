from src.time_series_analysis import decompose, volatility_regime, forecast_price


def test_decompose_returns_expected_columns(price_df):
    out = decompose(price_df["Close"])
    assert set(["trend", "seasonal", "resid"]).issubset(out.columns)


def test_decompose_short_series_uses_fallback(short_price_df):
    out = decompose(short_price_df["Close"], period=21)
    assert set(["trend", "seasonal", "resid"]).issubset(out.columns)
    assert (out["seasonal"] == 0.0).all()  # fallback path sets seasonal to 0


def test_volatility_regime_labels(price_df):
    regimes = volatility_regime(price_df["Close"])
    valid = regimes[regimes != "unknown"]
    assert valid.isin(["low", "normal", "high"]).all()


def test_forecast_price_returns_valid_result(price_df):
    result = forecast_price(price_df["Close"], horizon_days=5)
    assert result.horizon_days == 5
    assert len(result.forecast) == 5
    assert result.expected_direction in {"up", "down", "flat"}
    assert isinstance(result.expected_return_pct, float)


def test_forecast_price_short_series_falls_back(short_price_df):
    result = forecast_price(short_price_df["Close"], horizon_days=3)
    assert len(result.forecast) == 3
    assert result.method in {"ARIMA(2,1,2)", "naive-drift"}
