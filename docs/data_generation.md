# Data Generation

## Overview

`data_generator.py` creates **2.88 million records** of synthetic server telemetry data, simulating a fleet of 1,000 servers monitored over a 48-hour window at one-minute granularity. Anomalies are injected at a ~2% rate to produce a realistic imbalanced dataset for downstream anomaly detection.

## Output

```
data/raw/
├── date=2026-02-16/
│   └── data.csv (1.44M records, ~87.6 MB)
└── date=2026-02-17/
    └── data.csv (1.44M records, ~87.6 MB)
```

Data is stored using **Hive-style date partitioning** (`date=YYYY-MM-DD/`), enabling partition pruning at query time. A date-filtered query reads only the relevant partition (~87 MB) rather than the full dataset (~175 MB), which becomes critical at production scale (100 GB+).

## Metrics Tracked (Per Server, Per Minute)

| Metric | Description | Range |
|--------|-------------|-------|
| `cpu` | CPU utilization | 0 -- 100% |
| `memory` | Memory usage | 0 -- 100% |
| `disk_io` | Disk I/O throughput | MB/s |
| `net_in` / `net_out` | Network traffic | MB/s |
| `temperature` | Server temperature | Celsius |
| `error_count` | Application errors | Count |

Each server has a unique baseline ("personality") generated from configurable distributions in `config.py`, and per-minute values are sampled with Gaussian noise around that baseline.

## Injected Anomaly Types

| Anomaly | Behavior | Injection |
|---------|----------|-----------|
| **CPU Spike** | Sudden +40% increase in CPU utilization | Random |
| **Memory Leak** | Gradual upward drift (+0.5% per minute) | Random |
| **Disk Surge** | +300 MB/s spike in disk I/O | Random |
| **Error Burst** | +20 additional application errors | Random |

Anomalies are injected independently per record at a configurable rate (default 2%), producing a realistic class-imbalanced dataset where the vast majority of observations are normal.

## Design Decisions

- **Synthetic data** allows full control over volume, anomaly rates, and ground truth labels without requiring access to production infrastructure.
- **Hive-style partitioning** mirrors enterprise data lake conventions and enables efficient downstream reads in PySpark.
- **Per-server baselines** ensure that anomaly detection must account for individual server behavior rather than relying on global thresholds.
