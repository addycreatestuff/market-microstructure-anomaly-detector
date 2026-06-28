"""
Day 2: Feature Engineering
---------------------------
Transforms raw order book snapshots into microstructure features that
capture market behavior patterns -- not just price.

KEY FEATURES (and why each matters):

1. Order Flow Imbalance (OFI)
   Measures whether buy-side or sell-side pressure dominates.
   OFI = (bid_qty - ask_qty) / (bid_qty + ask_qty)
   Range [-1, 1]. Near +1 = heavy buy pressure, near -1 = heavy sell pressure.
   Sudden spikes can indicate spoofing or aggressive positioning.

2. Relative Spread
   spread / mid_price -- normalizes spread so it's comparable across
   different price regimes. Spread blowouts signal liquidity stress.

3. Depth Imbalance
   Same idea as OFI but using total depth (not just best level).
   Captures imbalance further into the book.

4. Rolling Volatility of Mid Price
   Realized volatility over a short rolling window. Anomalies often
   cluster around volatility regime shifts.

5. Mid Price Z-Score (rolling)
   How many standard deviations is current price from its recent mean.
   Flags abnormal short-term price dislocation.

6. Quote Intensity (rate of change of best bid/ask)
   Rapid quote changes without trades = possible spoofing/quote stuffing.
"""

import pandas as pd
import numpy as np


def compute_order_flow_imbalance(df: pd.DataFrame) -> pd.Series:
    """OFI using best bid/ask quantities."""
    num = df["best_bid_qty"] - df["best_ask_qty"]
    denom = df["best_bid_qty"] + df["best_ask_qty"]
    return num / denom.replace(0, np.nan)


def compute_depth_imbalance(df: pd.DataFrame) -> pd.Series:
    """Imbalance using total depth across top levels (not just best)."""
    num = df["bid_depth_total"] - df["ask_depth_total"]
    denom = df["bid_depth_total"] + df["ask_depth_total"]
    return num / denom.replace(0, np.nan)


def compute_relative_spread(df: pd.DataFrame) -> pd.Series:
    return df["spread"] / df["mid_price"]


def compute_rolling_volatility(df: pd.DataFrame, window: int = 15) -> pd.Series:
    """Realized volatility of log returns over a rolling window."""
    log_returns = np.log(df["mid_price"] / df["mid_price"].shift(1))
    return log_returns.rolling(window=window, min_periods=5).std()


def compute_price_zscore(df: pd.DataFrame, window: int = 30) -> pd.Series:
    """How many std devs current mid price is from its rolling mean."""
    rolling_mean = df["mid_price"].rolling(window=window, min_periods=10).mean()
    rolling_std = df["mid_price"].rolling(window=window, min_periods=10).std()
    return (df["mid_price"] - rolling_mean) / rolling_std.replace(0, np.nan)


def compute_quote_intensity(df: pd.DataFrame, window: int = 5) -> pd.Series:
    """
    Rate of quote changes -- sum of absolute changes in best bid/ask
    over a short rolling window. High intensity with low actual price
    movement can indicate quote stuffing.
    """
    bid_changes = df["best_bid"].diff().abs()
    ask_changes = df["best_ask"].diff().abs()
    intensity = (bid_changes + ask_changes).rolling(window=window, min_periods=2).sum()
    return intensity


def compute_depth_ratio_change(df: pd.DataFrame) -> pd.Series:
    """
    Sudden jump in total depth (bid+ask) relative to recent average.
    Catches sudden fake walls (spoofing) even when imbalance direction
    isn't obviously extreme.
    """
    total_depth = df["bid_depth_total"] + df["ask_depth_total"]
    rolling_avg_depth = total_depth.rolling(window=20, min_periods=5).mean()
    return total_depth / rolling_avg_depth.replace(0, np.nan)


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main entry point: takes raw order book dataframe, returns a new
    dataframe with engineered features ready for the anomaly detector.
    Keeps timestamp + original columns for traceability.
    """
    out = df.copy()

    out["ofi"] = compute_order_flow_imbalance(out)
    out["depth_imbalance"] = compute_depth_imbalance(out)
    out["relative_spread"] = compute_relative_spread(out)
    out["rolling_volatility"] = compute_rolling_volatility(out)
    out["price_zscore"] = compute_price_zscore(out)
    out["quote_intensity"] = compute_quote_intensity(out)
    out["depth_ratio_change"] = compute_depth_ratio_change(out)

    # Drop rows where rolling windows haven't warmed up yet (early NaNs)
    feature_cols = [
        "ofi", "depth_imbalance", "relative_spread", "rolling_volatility",
        "price_zscore", "quote_intensity", "depth_ratio_change"
    ]
    out = out.dropna(subset=feature_cols).reset_index(drop=True)

    return out


FEATURE_COLUMNS = [
    "ofi", "depth_imbalance", "relative_spread", "rolling_volatility",
    "price_zscore", "quote_intensity", "depth_ratio_change"
]


if __name__ == "__main__":
    raw = pd.read_csv("../data/BTCUSDT_orderbook_synthetic.csv", parse_dates=["timestamp"])
    features = build_feature_matrix(raw)

    print(f"Raw rows: {len(raw)} -> Feature rows after warmup drop: {len(features)}")
    print("\nFeature summary stats:")
    print(features[FEATURE_COLUMNS].describe().T[["mean", "std", "min", "max"]])

    out_path = "../data/BTCUSDT_features_synthetic.csv"
    features.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")