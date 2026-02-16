# ETL Pipeline

## Overview

`etl_pipeline.py` is a PySpark ETL job that loads the raw partitioned telemetry data, computes rolling window features per server, derives anomaly indicator metrics, and writes a curated dataset with **24 engineered features**. The pipeline processes all 2.88 million records.

## Pipeline Stages

1. **Load** -- Reads all CSV files from `data/raw/date=*/data.csv` with schema inference and timestamp casting.
2. **Time Features** -- Extracts `hour` (0--23) and `date` (yyyy-MM-dd) from the timestamp column.
3. **Rolling Window Aggregations** -- Computes per-server sliding window statistics using PySpark window functions.
4. **Derived Features** -- Creates ratio and deviation metrics that serve as anomaly indicators.
5. **Write** -- Saves the curated dataset to `data/curated/`, partitioned by date, in CSV format with headers.

## Window Functions

The core of the ETL uses PySpark `Window` specifications partitioned by `server_id` and ordered by `timestamp`:

```python
window_5min = Window \
    .partitionBy("server_id") \
    .orderBy("timestamp") \
    .rowsBetween(-5, 0)

df = df.withColumn("cpu_rolling_avg", avg("cpu").over(window_5min))
```

Because the window is partitioned by `server_id`, each server's rolling statistics are computed independently. This is the key property that enables horizontal scaling -- PySpark can distribute different servers across executor nodes with zero cross-partition dependencies.

### 5-Minute Rolling Window Features
- `cpu_rolling_avg`, `memory_rolling_avg`, `disk_io_rolling_avg`
- `net_in_rolling_avg`, `net_out_rolling_avg`
- `error_rolling_sum`

### 15-Minute Rolling Window Features
- `cpu_rolling_std`, `memory_rolling_std`, `disk_io_rolling_std`

### Derived Features
- `cpu_memory_ratio` -- CPU / Memory ratio (compute-bound vs memory-bound indicator)
- `net_in_out_ratio` -- Network asymmetry (inbound vs outbound traffic)
- `error_rate` -- Errors per 5-minute window
- `cpu_deviation` -- Distance from per-server rolling CPU average
- `memory_deviation` -- Distance from per-server rolling memory average

## Horizontal Scaling

The pipeline scales linearly with cluster size:

| Cluster Config | Servers per Executor | Throughput |
|----------------|---------------------|------------|
| 10 executors | 100 servers each | Baseline |
| 100 executors | 10 servers each | ~10x faster |

The shuffle bottleneck (window function computation) is managed via `spark.sql.shuffle.partitions` (set to 8 locally, tunable to 200+ in production).

## Why Per-Server Rolling Windows?

| Approach | Limitation |
|----------|------------|
| Static thresholds (`cpu > 90`) | Ignores per-server baselines; Server A at 90% may be normal |
| Global statistics (`cpu > mean + 3*std`) | Mixes all servers; loses individual behavior patterns |
| **Per-server rolling windows** | Each server compared to its own recent baseline; context-aware and horizontally scalable |
