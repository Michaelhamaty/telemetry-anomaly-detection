#central config for the whole project
#we keep servers, hours, paths, and all the metric knobs (mean, std, anomaly params) in one place
#so the rest of the pipeline just imports from here and stays in sync

import os

# Data generation parameters
N_SERVERS = 1000
HOURS = 48
MINUTES_PER_HOUR = 60

# Anomaly injection rate (fraction of records that will have anomalies)
ANOMALY_INJECTION_RATE = 0.02

# Output path for raw data
RAW_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")

# Output path for curated/processed data
CURATED_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "curated")

# Spark configuration
SPARK_APP_NAME = "TelemetryETL"
SPARK_MASTER = "local[*]"
SHUFFLE_PARTITIONS = 8

# Metrics configuration: mean, std, and anomaly parameters per metric
METRICS_CONFIG = {
    'cpu': {
        'mean': 50,
        'std': 10,
        'anomaly_spike': 40,
    },
    'memory': {
        'mean': 60,
        'std': 8,
        'anomaly_leak': 0.5,
    },
    'disk_io': {
        'mean': 200,
        'std': 50,
        'anomaly_surge': 300,
    },
    'net_in': {
        'mean': 500,
        'std': 100,
    },
    'net_out': {
        'mean': 300,
        'std': 80,
    },
    'temperature': {
        'mean': 65,
        'std': 5,
    },
    'error_count': {
        'mean': 1,
        'std': 2,
        'anomaly_burst': 20,
    },
}
