import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from feature_engineering import build_feature_matrix, FEATURE_COLUMNS


def fit_anomaly_detector(features_df: pd.DataFrame, contamination: float = 0.02):
    scaler = StandardScaler()
    X = scaler.fit_transform(features_df[FEATURE_COLUMNS])

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)

    # decision_function: higher = more normal, lower = more anomalous
    # We flip sign so higher = more anomalous (more intuitive for our use)
    raw_scores = model.decision_function(X)
    anomaly_score = -raw_scores
    predictions = model.predict(X)  # -1 = anomaly, 1 = normal

    return model, scaler, anomaly_score, predictions


def evaluate_against_known_anomalies(df: pd.DataFrame, predictions: np.ndarray):
    """
    Only works on synthetic data where df has 'is_injected_anomaly'.
    Computes precision/recall of the unsupervised detector against
    the known injected anomalies -- our sanity check that the model
    is actually catching real patterns and not just noise.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    y_true = df["is_injected_anomaly"].values
    y_pred = (predictions == -1).astype(int)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"Known anomalies in data : {y_true.sum()}")
    print(f"Flagged by model        : {y_pred.sum()}")
    print(f"Precision                : {precision:.3f}")
    print(f"Recall                   : {recall:.3f}")
    print(f"F1                       : {f1:.3f}")

    return {"precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    # ---- Step 1: Load synthetic data with ground truth ----
    raw = pd.read_csv("../data/BTCUSDT_orderbook_synthetic.csv", parse_dates=["timestamp"])
    features = build_feature_matrix(raw)

    # ---- Step 2: Fit detector ----
    model, scaler, anomaly_score, predictions = fit_anomaly_detector(
        features, contamination=0.02
    )
    features["anomaly_score"] = anomaly_score
    features["is_anomaly_pred"] = (predictions == -1).astype(int)

    # ---- Step 3: Validate against known injected anomalies ----
    print("=== Validation on synthetic data (known anomalies) ===")
    metrics = evaluate_against_known_anomalies(features, predictions)

    # ---- Step 4: Show top flagged anomalies ----
    print("\n=== Top 10 highest anomaly scores ===")
    top_anomalies = features.nlargest(10, "anomaly_score")[
        ["timestamp", "mid_price", "ofi", "depth_imbalance",
         "relative_spread", "anomaly_score", "is_injected_anomaly"]
    ]
    print(top_anomalies.to_string(index=False))

    # ---- Step 5: Save results ----
    out_path = "../output/synthetic_anomaly_results.csv"
    features.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")