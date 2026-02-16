# Server Telemetry Anomaly Detection Pipeline

**End-to-end PySpark pipeline that generates, processes, and analyzes 2.88M server telemetry records to detect infrastructure anomalies using both scikit-learn and Spark MLlib.**

`PySpark` `scikit-learn` `Spark MLlib` `Streamlit` `Plotly` `Pandas` `NumPy`

---

## Architecture

```mermaid
flowchart LR
    A["data_generator.py<br/>2.88M Records<br/>1,000 Servers x 48 Hours"] --> B["data/raw/<br/>Hive-Partitioned CSV"]
    B --> C["etl_pipeline.py<br/>PySpark Window Functions"]
    C --> D["data/curated/<br/>24 Engineered Features"]
    D --> E["train_model.py<br/>Isolation Forest"]
    D --> F["train_model_mllib.py<br/>KMeans Clustering"]
    E --> G["dashboard.py<br/>Streamlit + Plotly"]
    F --> G
```

---

## Project Overview

This project simulates an enterprise server monitoring environment -- the kind of telemetry infrastructure that large-scale compute and networking companies rely on to keep fleets of thousands of servers healthy. The pipeline:

1. **Generates** realistic synthetic telemetry for 1,000 servers over 48 hours (2.88M records) with injected anomalies (CPU spikes, memory leaks, disk surges, error bursts)
2. **Transforms** raw data through a PySpark ETL pipeline using window functions to compute per-server rolling statistics and derived anomaly indicators
3. **Detects anomalies** using two complementary ML approaches: an Isolation Forest (scikit-learn) for fast single-node detection, and a KMeans clustering pipeline (Spark MLlib) for distributed detection
4. **Visualizes** results in an interactive Streamlit dashboard with severity filtering, model comparison, and per-server drill-down

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Data Processing** | PySpark (Window Functions, DataFrames), Pandas, NumPy |
| **Machine Learning** | scikit-learn (Isolation Forest, StandardScaler), PySpark MLlib (KMeans, VectorAssembler, ML Pipelines) |
| **Visualization** | Streamlit, Plotly (Express + Graph Objects) |
| **Data Storage** | Hive-style partitioned CSV (`date=YYYY-MM-DD/`) |
| **Configuration** | Centralized Python config (`config.py`) |

---

## Pipeline Stages

### 1. Data Generation (`data_generator.py`)

Produces **2,880,000 records** (1,000 servers x 48 hours x 60 minutes) with 7 telemetry metrics per observation. Each server has a unique baseline, and anomalies are injected at a configurable rate (~2%) across four types:

| Anomaly Type | Behavior |
|-------------|----------|
| CPU Spike | Sudden +40% utilization increase |
| Memory Leak | Gradual upward drift over time |
| Disk Surge | +300 MB/s I/O spike |
| Error Burst | +20 application errors |

Data is written in **Hive-style date partitions** for efficient downstream query pruning.

### 2. ETL Pipeline (`etl_pipeline.py`)

PySpark job that loads partitioned raw data and engineers **24 features** through:

- **Rolling window aggregations** partitioned by `server_id` (5-minute and 15-minute windows for means, standard deviations, and sums)
- **Derived features** including CPU/memory ratio, network asymmetry, error rate, and per-server deviation metrics

The key design choice is `Window.partitionBy("server_id")` -- each server's rolling statistics are computed independently, enabling horizontal scaling with zero cross-partition dependencies.

```python
window_5min = Window.partitionBy("server_id").orderBy("timestamp").rowsBetween(-5, 0)
df = df.withColumn("cpu_rolling_avg", avg("cpu").over(window_5min))
```

### 3. Model Training

#### Isolation Forest (`train_model.py`)

Unsupervised anomaly detection using scikit-learn's Isolation Forest. Anomalous points are "easier to isolate" via random partitioning, producing shorter average path lengths. Preprocessed with StandardScaler; contamination set to 0.02 to match the injection rate.

#### KMeans Clustering (`train_model_mllib.py`)

Distributed anomaly detection via PySpark MLlib. Records are clustered into K=12 groups; points beyond the 98th percentile distance to their nearest centroid are flagged as anomalies. Implemented as a full Spark ML Pipeline (VectorAssembler -> StandardScaler -> KMeans).

### 4. Dashboard (`dashboard.py`)

Interactive Streamlit application with:

- **KPI metrics** -- total anomalies, affected servers, average CPU deviation, severity score
- **Anomaly timeline** -- scatter plot of CPU usage over time, colored by severity
- **Top servers** -- bar chart ranking servers by anomaly count
- **Severity distribution** -- histogram of anomaly scores
- **Model comparison** -- side-by-side metrics, agreement analysis, normalized score distributions, and per-server overlap between Isolation Forest and KMeans

![Dashboard Overview](assets/dashboard_overview.png)

![Model Comparison](assets/model_comparison.png)

---

## Results

| Metric | Value |
|--------|-------|
| Records processed | 2,880,000 |
| Engineered features | 24 |
| **Isolation Forest** | |
| Anomalies detected | 57,600 (2.0%) |
| Runtime | ~22 seconds |
| **KMeans (MLlib)** | |
| Anomalies detected | 78,385 (2.72%) |
| Runtime | ~84 seconds |

**Key finding:** Detected anomalies exhibit CPU deviations 10,000%+ higher than normal records and error rates 136% above baseline -- confirming the model successfully identifies records with extreme deviations from per-server rolling averages.

---

## Skills Demonstrated

| Skill | Implementation | Relevance |
|-------|---------------|-----------|
| **Anomaly Detection** | Isolation Forest (unsupervised, multivariate, 17 features) | Core ML technique for infrastructure monitoring |
| **Clustering** | KMeans via Spark MLlib (K=12, distance-based outlier scoring) | Distributed unsupervised learning |
| **Time-Series Feature Engineering** | Per-server rolling windows (5-min, 15-min) with deviation metrics | Temporal pattern extraction from sequential data |
| **PySpark ETL** | Window functions, partitionBy, date partitioning, shuffle tuning | Big data processing at scale |
| **scikit-learn** | Isolation Forest, StandardScaler, model evaluation | Single-node ML pipeline |
| **Spark MLlib** | VectorAssembler, StandardScaler, KMeans, ML Pipelines | Distributed ML pipeline |
| **Data Visualization** | Streamlit dashboard with Plotly charts, interactive filters, model comparison | Communicating insights to stakeholders |
| **Scalable Architecture** | Hive partitioning, per-server parallelism, configurable shuffle partitions | Production-ready design patterns |

---

## Scalability

This pipeline is designed to scale from a laptop to a cluster with minimal code changes:

- **Partition pruning** -- Hive-style `date=YYYY-MM-DD/` partitioning means date-filtered queries only scan relevant folders, reducing I/O linearly with selectivity.
- **Horizontal parallelism** -- `Window.partitionBy("server_id")` ensures each server's feature computation is independent. Adding executors directly increases throughput (1,000 servers across 10 executors = 100 servers each; across 100 executors = 10 each).
- **Tunable shuffle** -- `spark.sql.shuffle.partitions` is set to 8 locally but can be increased to 200+ for production-scale data.
- **Dual ML approach** -- scikit-learn for fast iteration on a single node; MLlib for distributed training and scoring when data exceeds driver memory.

---

## How to Run

### Prerequisites

- Python 3.10+
- Java 8 or 11 (required by PySpark)

### Setup

```bash
git clone https://github.com/<your-username>/server-telemetry-anomaly-detection.git
cd server-telemetry-anomaly-detection

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Execute the Pipeline

```bash
# 1. Generate synthetic telemetry data (2.88M records)
python data_generator.py

# 2. Run PySpark ETL pipeline (window functions + feature engineering)
python etl_pipeline.py

# 3. Train Isolation Forest anomaly detector (scikit-learn)
python train_model.py

# 4. Train KMeans anomaly detector (Spark MLlib)
python train_model_mllib.py

# 5. Launch interactive dashboard
streamlit run dashboard.py
```

---

## Project Structure

```
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.py                 # Centralized configuration (servers, paths, metrics, Spark settings)
├── data_generator.py         # Synthetic telemetry generator (2.88M records)
├── etl_pipeline.py           # PySpark ETL with window functions
├── train_model.py            # Isolation Forest anomaly detection (scikit-learn)
├── train_model_mllib.py      # KMeans anomaly detection (Spark MLlib)
├── dashboard.py              # Streamlit visualization dashboard
├── assets/
│   ├── dashboard_overview.png
│   └── model_comparison.png
└── docs/
    ├── data_generation.md    # Detailed data generation documentation
    ├── etl_pipeline.md       # ETL pipeline technical details
    └── model_training.md     # Model training methodology and results
```

---

## Detailed Documentation

- [Data Generation](docs/data_generation.md) -- synthetic data design, anomaly injection, partitioning strategy
- [ETL Pipeline](docs/etl_pipeline.md) -- window functions, feature engineering, horizontal scaling
- [Model Training](docs/model_training.md) -- Isolation Forest vs. KMeans, results, production considerations
