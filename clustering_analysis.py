"""
clustering_analysis.py (bonus)

The reference repos cluster individual Hyperliquid *wallets* into archetypes
(Revenge Traders, Tactical Scalpers, ...) using per-trader fill-level stats.
We don't have per-trader fill data for an arbitrary stock/crypto ticker, so
this bonus script instead clusters *trading days* into market-regime
archetypes using features any ticker actually has: sentiment score,
volatility, momentum, and next-day forward return. This is a genuinely
different (not renamed) use of K-Means, aimed at answering "what kind of day
is this, and how have similar days historically resolved?"

Usage:
    python clustering_analysis.py --ticker NVDA --start 2022-01-01
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from src.data_fetcher import fetch_price_history, fetch_vix, fetch_crypto_fear_greed, is_crypto_ticker
from src.sentiment_engine import compute_sentiment
from src.genai_insights import generate_cluster_metadata, is_configured

ARCHETYPE_NAMES = {
    0: "Calm Uptrend",
    1: "Panic / Capitulation",
    2: "Euphoric Melt-Up",
    3: "Choppy / Indecisive",
}


def parse_args():
    p = argparse.ArgumentParser(description="Cluster trading days into market-regime archetypes")
    p.add_argument("--ticker", required=True)
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--n-clusters", type=int, default=4)
    return p.parse_args()


def build_feature_frame(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    price_df = fetch_price_history(ticker, start, end)

    vix_df, crypto_fng_df = None, None
    if is_crypto_ticker(ticker):
        crypto_fng_df = fetch_crypto_fear_greed()
    else:
        try:
            vix_df = fetch_vix(start, end)
        except Exception:
            vix_df = None

    sentiment_df = compute_sentiment(price_df, vix_df=vix_df, crypto_fng_df=crypto_fng_df)

    close = price_df["Close"]
    features = pd.DataFrame(index=price_df.index)
    features["sentiment_score"] = sentiment_df["sentiment_score"]
    features["daily_return_pct"] = close.pct_change() * 100
    features["realized_vol_20d"] = close.pct_change().rolling(20).std() * (252 ** 0.5) * 100
    features["forward_return_5d_pct"] = (close.shift(-5) / close - 1) * 100
    return features.dropna()


def run(ticker: str, start: str, end: str | None, n_clusters: int):
    features = build_feature_frame(ticker, start, end)
    if len(features) < n_clusters * 5:
        raise SystemExit("Not enough data points for meaningful clustering; widen the date range.")

    X = features[["sentiment_score", "daily_return_pct", "realized_vol_20d"]]
    X_scaled = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    features["cluster"] = km.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, features["cluster"])
    print(f"\nClustering Quality (Silhouette Score): {sil_score:.3f} (Range: -1 to 1, higher is better)")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    features["pca_1"] = X_pca[:, 0]
    features["pca_2"] = X_pca[:, 1]
    
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=features, 
        x="pca_1", y="pca_2", 
        hue="cluster", palette="viridis", s=50, alpha=0.7
    )
    plt.title(f"Market Regime Clusters for {ticker} (PCA Projection)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Cluster")
    plt.savefig("cluster_visualization.png", bbox_inches='tight')
    print("Saved PCA visualization to cluster_visualization.png")
    plt.close()

    summary = (
        features.groupby("cluster")
        .agg(
            days=("cluster", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            avg_daily_return_pct=("daily_return_pct", "mean"),
            avg_realized_vol=("realized_vol_20d", "mean"),
            avg_forward_5d_return_pct=("forward_return_5d_pct", "mean"),
        )
        .sort_values("avg_sentiment")
        .round(2)
    )

    if is_configured():
        print("\n[GenAI] Generating cluster names and trading implications...")
        summary_json = summary.to_json(orient="index")
        metadata = generate_cluster_metadata(summary_json)
        
        if metadata:
            summary["GenAI_Name"] = summary.index.map(lambda c: metadata.get(str(c), {}).get("name", "Unknown"))
            summary["Confidence"] = summary.index.map(lambda c: str(metadata.get(str(c), {}).get("confidence", "")))
            summary["Implications"] = summary.index.map(lambda c: metadata.get(str(c), {}).get("implications", ""))

    print(f"\nMarket-regime clusters for {ticker} ({start} to {end or 'today'}):\n")
    pd.set_option('display.max_colwidth', None)
    print(summary.to_string())
    pd.reset_option('display.max_colwidth')
    print(
        "\nNote: cluster numbering is arbitrary; read the avg_sentiment / "
        "avg_realized_vol columns to interpret each regime rather than relying "
        "on a fixed name-to-number mapping."
    )
    return summary


if __name__ == "__main__":
    args = parse_args()
    run(args.ticker, args.start, args.end, args.n_clusters)
