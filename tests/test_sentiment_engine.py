import pandas as pd

from src.sentiment_engine import compute_sentiment, label_for_score


def test_label_for_score_buckets():
    assert label_for_score(5) == "Extreme Fear"
    assert label_for_score(25) == "Fear"
    assert label_for_score(50) == "Neutral"
    assert label_for_score(65) == "Greed"
    assert label_for_score(95) == "Extreme Greed"


def test_compute_sentiment_shape_and_range(price_df):
    out = compute_sentiment(price_df)
    assert len(out) == len(price_df)
    assert set(["sentiment_score", "sentiment_label"]).issubset(out.columns)

    valid_scores = out["sentiment_score"].dropna()
    assert (valid_scores >= 0).all() and (valid_scores <= 100).all()

    valid_labels = out["sentiment_label"].dropna()
    assert valid_labels.isin(
        ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed", "Unknown"]
    ).all()


def test_compute_sentiment_short_series_does_not_crash(short_price_df):
    out = compute_sentiment(short_price_df)
    assert len(out) == len(short_price_df)


def test_crypto_fng_blend_shifts_score(price_df):
    dates = price_df.index
    # An all-Extreme-Greed synthetic FNG feed should pull the blended score up
    # relative to the synthetic-only score.
    fng_df = pd.DataFrame({"date": dates, "fng_value": 95, "fng_label": "Extreme Greed"})

    no_fng = compute_sentiment(price_df)
    with_fng = compute_sentiment(price_df, crypto_fng_df=fng_df)

    valid_idx = no_fng["synthetic_score"].dropna().index
    assert (with_fng.loc[valid_idx, "sentiment_score"] >= no_fng.loc[valid_idx, "synthetic_score"] - 1e-6).mean() > 0.8
