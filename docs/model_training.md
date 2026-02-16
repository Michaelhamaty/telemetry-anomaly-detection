# Model Training

## Overview

This project implements **two anomaly detection approaches** on the curated telemetry features:

1. **Isolation Forest** (scikit-learn) -- a single-node unsupervised model purpose-built for anomaly detection
2. **KMeans Clustering** (PySpark MLlib) -- a distributed clustering approach that flags points far from cluster centroids

Both models are trained on the same curated feature set and their results are compared in the Streamlit dashboard.

---

## Approach 1: Isolation Forest (`train_model.py`)

### Algorithm

Isolation Forest detects anomalies by measuring how easily a data point can be "isolated" through random partitioning. Anomalous points require fewer random splits to isolate, producing shorter average path lengths in the ensemble of isolation trees.

### Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `contamination` | 0.02 | Matches the ~2% anomaly injection rate |
| `n_estimators` | 100 (default) | Standard ensemble size |
| Preprocessing | `StandardScaler` | Normalizes features to zero mean, unit variance |

### Features Used (up to 17)

**Rolling Statistics:** `cpu_rolling_avg`, `memory_rolling_avg`, `disk_io_rolling_avg`, `cpu_rolling_std`, `memory_rolling_std`, `disk_io_rolling_std`, `error_rolling_sum`

**Raw Metrics:** `cpu`, `memory`, `disk_io`, `temperature`, `error_count`

**Derived:** `cpu_memory_ratio`, `net_in_out_ratio`, `error_rate`, `cpu_deviation`, `memory_deviation`

### Results

| Metric | Value |
|--------|-------|
| Total records scored | 2,880,000 |
| Anomalies detected | 57,600 (2.0%) |
| Runtime | ~22 seconds |
| Score range | [-0.153, 0.172] |

### Key Finding

Detected anomalies exhibit significantly elevated deviation metrics:

```
Metric               Normal     Anomaly    Difference
-------------------------------------------------
cpu_deviation        -0.07      +7.08      +10,422%
memory_deviation     +0.02      -1.83      -7,837%
error_rate           0.39       0.92       +136%
```

The model successfully identifies records with extreme deviations from their per-server rolling averages.

---

## Approach 2: KMeans Clustering (`train_model_mllib.py`)

### Algorithm

KMeans groups records into K clusters. Records with high distance to their nearest cluster centroid are flagged as anomalies (the 98th percentile of distances serves as the threshold).

### Pipeline

```
VectorAssembler → StandardScaler → KMeans (k=12)
```

This is implemented as a PySpark ML Pipeline for reproducibility and ease of deployment.

### Results

| Metric | Value |
|--------|-------|
| Total records scored | 2,880,000 |
| Anomalies detected | 78,385 (2.72%) |
| Runtime | ~84 seconds |
| Distance threshold (P98) | 4.7451 |

### Trade-offs: Isolation Forest vs. KMeans

| Dimension | Isolation Forest (sklearn) | KMeans (MLlib) |
|-----------|---------------------------|----------------|
| Execution | Single-node | Distributed (Spark) |
| Speed | ~22s | ~84s |
| Anomaly definition | Isolation depth | Distance to centroid |
| Scalability | Limited by driver memory | Scales with cluster |
| Detection rate | 2.0% | 2.72% |

Both models are compared side-by-side in the dashboard, including agreement analysis (which records both models flag) and per-server overlap visualization.

---

## Production Considerations

### Deployment Modes
- **Batch scoring** -- Run nightly on previous day's data; flag anomalies for investigation
- **Real-time scoring** -- Load model into Spark Streaming for sub-second alerting
- **Model retraining** -- Weekly/monthly schedule to adapt to shifting server behavior (concept drift)

### Scaling
- Isolation Forest trains in O(n log n) and benefits from sampling at scale
- KMeans via MLlib distributes both training and scoring across the Spark cluster
- The curated feature pipeline (ETL) scales linearly with executor count
