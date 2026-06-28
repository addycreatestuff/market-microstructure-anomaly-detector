# Market Microstructure Anomaly Detector

Detects unusual order book behavior in live cryptocurrency markets — order flow imbalances, liquidity vacuums, and spoofing-like patterns — using unsupervised anomaly detection on engineered microstructure features.

This isn't a price prediction model. It's about market *mechanics*: how liquidity, order flow, and quoting behavior shift in the moments around abnormal activity.

![Dashboard preview](output/real_dashboard.png)

## Why this project

Most "AI in finance" portfolio projects predict price direction from OHLC candles. That's a saturated, largely unconvincing space — price is notoriously close to a random walk at short horizons, and these projects rarely demonstrate anything about how markets actually work.

This project instead looks one level deeper, at the **order book** itself: the live record of resting buy/sell orders that actually determines execution, liquidity, and short-term price impact. Concepts like order flow imbalance and depth asymmetry are part of the everyday vocabulary at market-making and prop trading firms — this project is an attempt to engage with that vocabulary directly, rather than simulate it.

## What it does

1. **Collects** live order book snapshots and trade data from Binance's public REST API (`src/collect_data.py`)
2. **Engineers** seven microstructure features from the raw book state (`src/feature_engineering.py`)
3. **Detects** anomalies using an unsupervised Isolation Forest (`src/anomaly_detector.py`)
4. **Visualizes** results as an interactive dashboard overlaying flagged anomalies on price and order flow (`src/visualize.py`)

## Features engineered

| Feature | What it captures |
|---|---|
| Order Flow Imbalance (OFI) | Buy vs. sell pressure at the best bid/ask |
| Depth Imbalance | Same idea, using total depth across top order book levels |
| Relative Spread | Bid-ask spread normalized by price, comparable across regimes |
| Rolling Volatility | Realized volatility of mid-price log returns |
| Price Z-Score | Short-term price dislocation from its rolling mean |
| Quote Intensity | Rate of best bid/ask changes — high intensity with no real price movement can indicate quote stuffing |
| Depth Ratio Change | Sudden jumps in total depth relative to its recent average — catches fake "walls" |

## Methodology

**Model**: Isolation Forest, chosen deliberately over more complex approaches (autoencoders, etc.) for three reasons — it's unsupervised (there's no labeled "this was manipulation" dataset to train on in the real world), it performs well in moderate feature dimensions without needing large amounts of data, and it produces an anomaly *score* rather than a black-box binary label, which is more useful for ranking severity and more defensible to explain than a deep model.

**Validation**: There's no ground truth for real market manipulation, so validating directly on live data is not possible. To address this, a synthetic order book dataset was generated with statistically realistic price/spread/depth dynamics and *known, deliberately injected* anomalies (fake liquidity walls, liquidity vacuums, imbalance bursts). The detector was tuned and validated against this labeled set before being applied to real data.

**Results on synthetic validation set** (32 known injected anomalies, 2000 snapshots):

| Metric | Value |
|---|---|
| Precision | 0.60 |
| Recall | 0.75 |
| F1 | 0.667 |

The model's top 10 highest-confidence anomaly scores were **100% true positives** — its severity *ranking* is considerably stronger than its binary precision, which matters more in a practical monitoring context (you usually care about "show me today's weirdest moments," not a fixed threshold).

**Applied to real data**: Running the same pipeline on live BTC/USDT order book snapshots collected from Binance surfaced moments of genuinely extreme one-sided pressure (order flow imbalance and depth imbalance both exceeding ±0.95) — consistent with real, interpretable microstructure events rather than noise.

## Honest limitations

- The real-data collection window was relatively short (a few hundred snapshots), since continuous historical L2 order book data isn't freely available — Binance only exposes the *current* book, not a historical depth feed. A production version would run continuous collection over days/weeks.
- "Contamination" (expected anomaly rate) is a tunable assumption set to roughly match the synthetic injection rate, not a value the model derives independently. This is a modeling choice, not ground truth.
- With limited real data, some flagged events may reflect the natural tail of normal short-term fluctuation rather than a mechanistically distinct event (e.g., actual spoofing). The synthetic validation gives confidence the *method* works; it doesn't prove every real-data flag is true manipulation.
- Only top-of-book + shallow depth (5 levels) is used. A full L2/L3 book would allow richer features (e.g., order book slope, level-by-level imbalance decay).

## Project structure

```
microstructure-anomaly-detector/
├── data/                          # Raw and synthetic order book data
├── src/
│   ├── collect_data.py            # Live Binance data collection
│   ├── generate_synthetic_data.py # Synthetic data with labeled anomalies
│   ├── feature_engineering.py     # Microstructure feature pipeline
│   ├── anomaly_detector.py        # Isolation Forest model + validation
│   ├── run_on_real_data.py        # Apply pipeline to real collected data
│   └── visualize.py               # Interactive dashboard generation
├── output/                         # Generated dashboards and results
└── requirements.txt
```

## Running it yourself

```bash
pip install -r requirements.txt

# Collect real data (run for a few hours in the background)
cd src
python collect_data.py --symbol BTCUSDT --duration_hours 6 --interval_sec 60

# Or generate synthetic data with known anomalies instantly
python generate_synthetic_data.py

# Run the full detection pipeline
python anomaly_detector.py          # validates against synthetic ground truth
python run_on_real_data.py          # applies to real collected data

# Generate the interactive dashboard
python visualize.py
```

## Tech stack

Python, pandas, NumPy, scikit-learn (Isolation Forest), Plotly, Binance public REST API.

## What I'd build next

- Continuous multi-day collection across several symbols to study cross-asset anomaly co-occurrence
- Full L2 depth features (order book slope, level-decay imbalance)
- A streaming version that flags anomalies in near real-time rather than batch
