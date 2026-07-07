from src.signal_engine import generate_signal
from src.time_series_analysis import ForecastResult


def _fc(direction, ret=2.0):
    return ForecastResult(horizon_days=5, forecast=None, method="test", expected_direction=direction, expected_return_pct=ret)


def test_extreme_fear_oversold_uptrend_bullish_forecast_is_buy():
    sig = generate_signal(
        sentiment_label="Extreme Fear",
        sentiment_score=10,
        rsi=25,
        trend_score=65,
        forecast=_fc("up"),
        volatility_regime="normal",
    )
    assert sig.action == "BUY"
    assert sig.confidence > 0
    assert len(sig.rationale) > 0


def test_extreme_greed_overbought_downtrend_bearish_forecast_is_sell():
    sig = generate_signal(
        sentiment_label="Extreme Greed",
        sentiment_score=90,
        rsi=80,
        trend_score=30,
        forecast=_fc("down", ret=-3.0),
        volatility_regime="normal",
    )
    assert sig.action == "SELL"


def test_neutral_everything_is_hold():
    sig = generate_signal(
        sentiment_label="Neutral",
        sentiment_score=50,
        rsi=50,
        trend_score=50,
        forecast=_fc("flat", ret=0.0),
        volatility_regime="normal",
    )
    assert sig.action == "HOLD"


def test_high_volatility_reduces_confidence():
    kwargs = dict(sentiment_label="Extreme Fear", sentiment_score=10, rsi=25, trend_score=65, forecast=_fc("up"))
    normal_conf = generate_signal(**kwargs, volatility_regime="normal").confidence
    high_conf = generate_signal(**kwargs, volatility_regime="high").confidence
    assert high_conf < normal_conf


def test_confidence_is_bounded():
    sig = generate_signal("Extreme Fear", 10, 25, 65, _fc("up"), "high")
    assert 0 <= sig.confidence <= 100
