import requests
import time
import csv
import os
import argparse
from datetime import datetime, timezone

BASE_URL = "https://api.binance.com/api/v3"


def get_order_book(symbol: str, limit: int = 20) -> dict:
    """Fetch current order book snapshot (top N bids/asks)."""
    resp = requests.get(
        f"{BASE_URL}/depth",
        params={"symbol": symbol, "limit": limit},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


def get_recent_trades(symbol: str, limit: int = 100) -> list:
    """Fetch most recent trades."""
    resp = requests.get(
        f"{BASE_URL}/trades",
        params={"symbol": symbol, "limit": limit},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


def extract_book_features(book: dict, top_n: int = 5) -> dict:
    """
    Collapse a raw order book snapshot into a flat row of features.
    We keep top_n levels on each side -- enough to compute imbalance
    and depth without storing the entire book.
    """
    bids = book["bids"][:top_n]  # list of [price, qty] strings
    asks = book["asks"][:top_n]

    bid_prices = [float(p) for p, _ in bids]
    bid_qtys = [float(q) for _, q in bids]
    ask_prices = [float(p) for p, _ in asks]
    ask_qtys = [float(q) for _, q in asks]

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "best_bid": bid_prices[0],
        "best_ask": ask_prices[0],
        "best_bid_qty": bid_qtys[0],
        "best_ask_qty": ask_qtys[0],
        "bid_depth_total": sum(bid_qtys),
        "ask_depth_total": sum(ask_qtys),
        "mid_price": (bid_prices[0] + ask_prices[0]) / 2,
        "spread": ask_prices[0] - bid_prices[0],
    }
    return row


def append_row(filepath: str, row: dict):
    """Append a single row to CSV, writing header if file doesn't exist yet."""
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def append_trades(filepath: str, trades: list, symbol: str):
    """Append recent trades to a separate CSV, deduping by trade id."""
    file_exists = os.path.isfile(filepath)
    seen_ids = set()
    if file_exists:
        with open(filepath, "r") as f:
            reader = csv.DictReader(f)
            for r in reader:
                seen_ids.add(r["id"])

    with open(filepath, "a", newline="") as f:
        fieldnames = ["id", "price", "qty", "time", "isBuyerMaker", "symbol"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for t in trades:
            if str(t["id"]) not in seen_ids:
                writer.writerow({
                    "id": t["id"],
                    "price": t["price"],
                    "qty": t["qty"],
                    "time": t["time"],
                    "isBuyerMaker": t["isBuyerMaker"],
                    "symbol": symbol,
                })
                seen_ids.add(str(t["id"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--duration_hours", type=float, default=6.0)
    parser.add_argument("--interval_sec", type=int, default=60)
    parser.add_argument("--outdir", default="../data")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    book_path = os.path.join(args.outdir, f"{args.symbol}_orderbook.csv")
    trades_path = os.path.join(args.outdir, f"{args.symbol}_trades.csv")

    n_iterations = int((args.duration_hours * 3600) / args.interval_sec)
    print(f"Collecting {args.symbol} data for {args.duration_hours}h "
          f"({n_iterations} snapshots, every {args.interval_sec}s)")
    print(f"Order book -> {book_path}")
    print(f"Trades     -> {trades_path}")

    for i in range(n_iterations):
        try:
            book = get_order_book(args.symbol, limit=20)
            row = extract_book_features(book, top_n=5)
            append_row(book_path, row)

            trades = get_recent_trades(args.symbol, limit=100)
            append_trades(trades_path, trades, args.symbol)

            if i % 10 == 0:
                print(f"[{i}/{n_iterations}] mid={row['mid_price']:.2f} "
                      f"spread={row['spread']:.4f}")

        except requests.exceptions.RequestException as e:
            print(f"Request failed at iteration {i}: {e}. Retrying next cycle.")

        time.sleep(args.interval_sec)

    print("Collection complete.")


if __name__ == "__main__":
    main()