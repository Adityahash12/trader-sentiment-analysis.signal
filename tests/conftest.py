import numpy as np
import pandas as pd
import pytest


def _make_price_df(seed=0, n=400, start_price=100.0, vol=0.02, drift=0.0003):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    rets = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = close * (1 - np.abs(rng.normal(0, vol / 2, n)))
    open_ = np.roll(close, 1)
    open_[0] = start_price
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1_000_000},
        index=dates,
    )
    df.index.name = "date"
    return df


@pytest.fixture
def price_df():
    return _make_price_df(seed=1)


@pytest.fixture
def short_price_df():
    """Deliberately shorter than a full year, to exercise fallback paths."""
    return _make_price_df(seed=2, n=40)
