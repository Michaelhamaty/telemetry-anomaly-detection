#anomaly detection using sklearn's Isolation Forest
#we read the curated (feature-engineered) data from the ETL step and flag the weird points
#this script is all pandas + sklearn; the MLlib version in train_model_mllib.py does the same idea with Spark

import pandas as pd
import numpy as np
import os
import glob
import json
import time
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from config import CURATED_DATA_PATH

# Output paths
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ANOMALIES_OUTPUT = os.path.join(MODELS_DIR, "detected_anomalies.csv")
SKLEARN_METRICS_PATH = os.path.join(MODELS_DIR, "sklearn_metrics.json")


#grab all the curated CSV files that the ETL wrote (partitioned by date) and concat them into one dataframe
def load_curated_data():
    print("Loading curated data...")

    csv_files = glob.glob(os.path.join(CURATED_DATA_PATH, "**", "*.csv"), recursive=True)

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {CURATED_DATA_PATH}. "
            "Run 'python etl_pipeline.py' first."
        )

    dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    print(f"Loaded {len(df):,} records from {len(csv_files)} files")
    print(f"Columns: {list(df.columns)}")

    return df


#fit an Isolation Forest on our feature matrix; it randomly partitions the space and points that get isolated fast are "anomalies"
#score is negative = more anomalous, positive = more normal; we set contamination to match our ~2% injection rate
def train_isolation_forest(df):
    print("\nTraining Isolation Forest...")

    feature_cols = [
        'cpu', 'memory', 'disk_io', 'temperature', 'error_count',
        'cpu_rolling_avg', 'memory_rolling_avg', 'disk_io_rolling_avg',
        'cpu_rolling_std', 'memory_rolling_std', 'disk_io_rolling_std',
        'error_rolling_sum', 'cpu_memory_ratio', 'net_in_out_ratio',
        'error_rate', 'cpu_deviation', 'memory_deviation'
    ]

    available_cols = [c for c in feature_cols if c in df.columns]
    print(f"   Using {len(available_cols)} features: {available_cols}")

    features = df[available_cols].copy()

    #rolling windows leave NaNs at the edges so we fill those with 0
    features = features.fillna(0)

    #scale so no single feature dominates
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    #contamination=0.02 lines up with the ~2% anomaly rate we injected in the data generator
    model = IsolationForest(
        n_estimators=100,
        contamination=0.02,
        random_state=42,
        n_jobs=-1
    )

    print("   Fitting model (this may take a minute on 2.88M rows)...")
    predictions = model.fit_predict(features_scaled)
    scores = model.decision_function(features_scaled)

    #stick predictions and scores back on the dataframe; -1 = anomaly, 1 = normal
    df['anomaly_prediction'] = predictions
    df['anomaly_score'] = scores

    n_anomalies = (predictions == -1).sum()
    print(f"\nModel trained!")
    print(f"   Total records: {len(df):,}")
    print(f"   Anomalies detected: {n_anomalies:,} ({100 * n_anomalies / len(df):.2f}%)")
    print(f"   Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    return df, model


#write just the anomaly rows to CSV so the dashboard can load them without pulling the full dataset
def save_anomalies(df):
    print("\nSaving detected anomalies...")

    os.makedirs(MODELS_DIR, exist_ok=True)

    anomalies = df[df['anomaly_prediction'] == -1].copy()

    output_cols = [
        'timestamp', 'server_id', 'cpu', 'memory', 'disk_io',
        'temperature', 'error_count', 'cpu_rolling_avg', 'memory_rolling_avg',
        'cpu_rolling_std', 'cpu_memory_ratio', 'error_rate',
        'cpu_deviation', 'memory_deviation', 'anomaly_score'
    ]
    available_output = [c for c in output_cols if c in anomalies.columns]
    anomalies = anomalies[available_output]

    anomalies.to_csv(ANOMALIES_OUTPUT, index=False)

    file_size = os.path.getsize(ANOMALIES_OUTPUT)
    print(f"Saved {len(anomalies):,} anomalies to {ANOMALIES_OUTPUT}")
    print(f"File size: {file_size / 1024:.0f} KB")

    return anomalies


#dump a quick summary to the console: count, affected servers, stats, and the top 5 worst by score
def preview_anomalies(anomalies):
    print("\n" + "=" * 60)
    print("ANOMALY DETECTION RESULTS")
    print("=" * 60)

    print(f"\nTotal anomalies: {len(anomalies):,}")
    print(f"Affected servers: {anomalies['server_id'].nunique()}")

    print("\nAnomaly Statistics:")
    print(anomalies[['cpu', 'memory', 'error_count', 'anomaly_score']].describe().round(2))

    print("\nTop 5 Most Severe Anomalies:")
    top5 = anomalies.nsmallest(5, 'anomaly_score')
    print(top5[['timestamp', 'server_id', 'cpu', 'anomaly_score']].to_string(index=False))


#write runtime and summary stats to JSON so the dashboard can show sklearn vs MLlib side by side
def save_sklearn_metrics(df, anomalies, runtime_seconds):
    metrics = {
        "model": "Isolation Forest (sklearn)",
        "runtime_seconds": round(runtime_seconds, 2),
        "total_records": len(df),
        "anomalies_detected": len(anomalies),
        "anomaly_rate_pct": round(100 * len(anomalies) / len(df), 2),
        "score_min": round(float(df["anomaly_score"].min()), 4),
        "score_max": round(float(df["anomaly_score"].max()), 4),
        "score_mean": round(float(df["anomaly_score"].mean()), 4),
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(SKLEARN_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {SKLEARN_METRICS_PATH}")


if __name__ == "__main__":
    print("Starting Anomaly Detection")
    print("=" * 60)

    df = load_curated_data()
    t0 = time.time()
    df, model = train_isolation_forest(df)
    runtime_seconds = time.time() - t0
    anomalies = save_anomalies(df)
    save_sklearn_metrics(df, anomalies, runtime_seconds)
    preview_anomalies(anomalies)

    print("\n" + "=" * 60)
    print("ANOMALY DETECTION COMPLETE!")
    print("=" * 60)
    print(f"\nAnomalies saved to: {ANOMALIES_OUTPUT}")
    print(f"Next step: Run 'streamlit run dashboard.py' to visualize")
