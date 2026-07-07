"""
signal_engine.py

Combines the sentiment score, technical state (RSI/trend), and the
time-series forecast into a single BUY / HOLD / SELL signal with a
confidence score (0-100) and a plain-English rationale.

This is intentionally a transparent, rule-based scoring system (not a black
box) so every recommendation can be traced back to the inputs that drove it.
Educational use only — not financial advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.time_series_analysis import ForecastResult


@dataclass
class Signal:
    action: str  # "BUY", "SELL", "HOLD"
    confidence: float  # 0-100
    rationale: list[str] = field(default_factory=list)


def generate_signal(
    sentiment_label: str,
    sentiment_score: float,
    rsi: float,
    trend_score: float,
    forecast: ForecastResult,
    volatility_regime: str,
) -> Signal:
    points = 0  # positive => bullish, negative => bearish
    rationale = []

    # 1. Contrarian sentiment read: extreme fear often marks local bottoms
    #    (capitulation/forced selling), extreme greed marks local tops.
    if sentiment_label == "Extreme Fear":
        points += 2
        rationale.append("Extreme Fear often reflects capitulation/forced selling, a historical contrarian buy zone.")
    elif sentiment_label == "Fear":
        points += 1
        rationale.append("Fear regime: mild contrarian tailwind, but not extreme enough to lean in hard.")
    elif sentiment_label == "Greed":
        points -= 1
        rationale.append("Greed regime: upside may be getting crowded; trim conviction.")
    elif sentiment_label == "Extreme Greed":
        points -= 2
        rationale.append("Extreme Greed often precedes pullbacks as euphoria fades.")
    else:
        rationale.append("Neutral sentiment: no strong tailwind or headwind from crowd psychology.")

    # 2. RSI overbought/oversold
    if rsi < 30:
        points += 1
        rationale.append(f"RSI={rsi:.1f} is oversold, supportive of a bounce.")
    elif rsi > 70:
        points -= 1
        rationale.append(f"RSI={rsi:.1f} is overbought, raising pullback risk.")

    # 3. Trend alignment
    if trend_score > 60:
        points += 1
        rationale.append("Short-term trend (20-session slope) is positive.")
    elif trend_score < 40:
        points -= 1
        rationale.append("Short-term trend (20-session slope) is negative.")

    # 4. Forecast direction
    if forecast.expected_direction == "up":
        points += 1
        rationale.append(
            f"{forecast.method} forecast implies +{forecast.expected_return_pct:.1f}% over {forecast.horizon_days} sessions."
        )
    elif forecast.expected_direction == "down":
        points -= 1
        rationale.append(
            f"{forecast.method} forecast implies {forecast.expected_return_pct:.1f}% over {forecast.horizon_days} sessions."
        )

    # 5. Volatility as a confidence dampener, not a directional signal
    vol_penalty = 15 if volatility_regime == "high" else 0
    if vol_penalty:
        rationale.append("High volatility regime: sizing/confidence reduced regardless of direction.")

    if points >= 2:
        action = "BUY"
    elif points <= -2:
        action = "SELL"
    else:
        action = "HOLD"

    # Confidence scales with |points| out of a max plausible 5, then dampened by volatility.
    raw_confidence = min(abs(points) / 5 * 100, 100)
    confidence = max(raw_confidence - vol_penalty, 10)

    return Signal(action=action, confidence=round(confidence, 1), rationale=rationale)
