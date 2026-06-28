"""
Synthetic order book data generator.

WHY THIS EXISTS:
Real data collection takes hours (you're polling a live API over time).
This script generates statistically realistic synthetic order book +
trade data so we can build and validate the ENTIRE pipeline today,
then swap in your real collected data once collect_data.py has run
long enough on your machine.

The synthetic data includes deliberately injected anomalies (spoofing-like
bursts, liquidity vacuums) so we can verify the detector actually catches
known events -- a sanity check real unlabeled data can't give you.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_synthetic_orderbook(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    start_time = datetime(2026, 6, 16, 0, 0, 0)
    timestamps = [start_time + timedelta(minutes=i) for i in range(n_rows)]

    # Base mid price follows a slow random walk (like real BTC price action)
    price_steps = rng.normal(loc=0, scale=8, size=n_rows)
    mid_price = 65000 + np.cumsum(price_steps)

    # Normal spread is small and stable
    base_spread = rng.normal(loc=1.5, scale=0.3, size=n_rows).clip(min=0.1)

    # Normal depth: similar size on both sides most of the time
    bid_depth = rng.normal(loc=15, scale=3, size=n_rows).clip(min=0.5)
    ask_depth = rng.normal(loc=15, scale=3, size=n_rows).clip(min=0.5)

    best_bid_qty = rng.normal(loc=1.2, scale=0.4, size=n_rows).clip(min=0.01)
    best_ask_qty = rng.normal(loc=1.2, scale=0.4, size=n_rows).clip(min=0.01)

    # --- Inject anomalies we KNOW about, to validate detection later ---
    anomaly_indices = []

    # Anomaly type 1: "spoofing-like" sudden one-sided depth spike (fake wall)
    spoof_idx = rng.choice(range(200, n_rows - 200), size=4, replace=False)
    for idx in spoof_idx:
        bid_depth[idx:idx+3] *= rng.uniform(8, 15)  # huge fake bid wall appears
        anomaly_indices.extend(range(idx, idx+3))

    # Anomaly type 2: liquidity vacuum (spread blows out, depth collapses)
    vacuum_idx = rng.choice(range(200, n_rows - 200), size=3, replace=False)
    for idx in vacuum_idx:
        base_spread[idx:idx+4] *= rng.uniform(6, 12)
        bid_depth[idx:idx+4] *= 0.15
        ask_depth[idx:idx+4] *= 0.15
        anomaly_indices.extend(range(idx, idx+4))

    # Anomaly type 3: sharp imbalance burst (aggressive one-sided pressure)
    imbalance_idx = rng.choice(range(200, n_rows - 200), size=4, replace=False)
    for idx in imbalance_idx:
        best_bid_qty[idx:idx+2] *= rng.uniform(5, 9)
        anomaly_indices.extend(range(idx, idx+2))

    best_bid = mid_price - base_spread / 2
    best_ask = mid_price + base_spread / 2

    df = pd.DataFrame({
        "timestamp": timestamps,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "best_bid_qty": best_bid_qty,
        "best_ask_qty": best_ask_qty,
        "bid_depth_total": bid_depth,
        "ask_depth_total": ask_depth,
        "mid_price": mid_price,
        "spread": base_spread,
    })

    df["is_injected_anomaly"] = 0
    df.loc[sorted(set(anomaly_indices)), "is_injected_anomaly"] = 1

    return df


if __name__ == "__main__":
    df = generate_synthetic_orderbook(n_rows=2000)
    out_path = "../data/BTCUSDT_orderbook_synthetic.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(f"Injected anomalies: {df['is_injected_anomaly'].sum()} rows")
    print(df.head())