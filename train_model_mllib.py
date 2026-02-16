#anomaly detection using PySpark MLlib: we cluster with KMeans and treat points far from their centroid as anomalies
#same curated data as the sklearn script but the whole pipeline runs in Spark (assemble -> scale -> cluster -> distance -> threshold)
#keeps everything distributed so we're not pulling 2.88M rows into one machine

import os
import sys
import json
import time
import shutil
import glob

#force workers to use the same Python as the driver so we don't get version mismatch errors when the UDF runs
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, lit
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml import Pipeline
from pyspark.ml.linalg import DenseVector

from config import CURATED_DATA_PATH, SPARK_APP_NAME, SPARK_MASTER, SHUFFLE_PARTITIONS, ANOMALY_INJECTION_RATE

# Output paths
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ANOMALIES_OUTPUT_MLLIB = os.path.join(MODELS_DIR, "detected_anomalies_mllib.csv")
MLIB_METRICS_PATH = os.path.join(MODELS_DIR, "mllib_metrics.json")

#same feature set as train_model.py so we can compare apples to apples
FEATURE_COLS = [
    "cpu", "memory", "disk_io", "temperature", "error_count",
    "cpu_rolling_avg", "memory_rolling_avg", "disk_io_rolling_avg",
    "cpu_rolling_std", "memory_rolling_std", "disk_io_rolling_std",
    "error_rolling_sum", "cpu_memory_ratio", "net_in_out_ratio",
    "error_rate", "cpu_deviation", "memory_deviation",
]

OUTPUT_COLS = [
    "timestamp", "server_id", "cpu", "memory", "disk_io",
    "temperature", "error_count", "cpu_rolling_avg", "memory_rolling_avg",
    "cpu_rolling_std", "cpu_memory_ratio", "error_rate",
    "cpu_deviation", "memory_deviation", "anomaly_score",
]

KMEANS_K = 12
ANOMALY_PERCENTILE = 98  #flag top 2% by distance as anomalies (same ballpark as our injection rate)


#same spark setup as the ETL: app name, master, shuffle partitions, driver memory
def create_spark_session():
    spark = SparkSession.builder \
        .appName("TelemetryAnomalyMLlib") \
        .master(SPARK_MASTER) \
        .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTITIONS)) \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


#read all the curated partition folders into one Spark dataframe (same layout the ETL wrote)
def load_curated_data(spark):
    print("Loading curated data with PySpark...")
    path = os.path.join(CURATED_DATA_PATH, "*", "*.csv")
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    df = df.withColumn("timestamp", col("timestamp").cast("timestamp"))
    n = df.count()
    print(f"Loaded {n:,} records")
    return df


#only use feature columns that actually exist in the schema (in case the ETL changed)
def get_available_feature_cols(df):
    available = [c for c in FEATURE_COLS if c in df.columns]
    print(f"   Using {len(available)} features: {available}")
    return available


#assemble numeric cols into a vector, scale them, then run KMeans; handleInvalid=skip drops rows with nulls in the feature cols
def build_pipeline(feature_cols):
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features",
        handleInvalid="skip",
    )
    scaler = StandardScaler(
        inputCol="features",
        outputCol="scaledFeatures",
        withMean=True,
        withStd=True,
    )
    kmeans = KMeans(
        featuresCol="scaledFeatures",
        predictionCol="prediction",
        k=KMEANS_K,
        seed=42,
    )
    return Pipeline(stages=[assembler, scaler, kmeans])


#for each row we already have the cluster id (prediction); now we add the distance from that point to its cluster center
#that distance is our anomaly score: the farther you are from your centroid, the weirder you look
def add_distance_to_centroid(df, kmeans_model):
    centers = kmeans_model.clusterCenters()

    def distance_udf(vec, pred):
        if vec is None or pred is None:
            return 0.0
        c = centers[int(pred)]
        return float(vec.squared_distance(c) ** 0.5)

    dist_udf = udf(distance_udf, DoubleType())
    return df.withColumn("anomaly_score", dist_udf(col("scaledFeatures"), col("prediction")))


#get the value at the given percentile (e.g. 98th) so we can threshold: everything above that = anomaly
def get_percentile_threshold(df, score_col, percentile):
    quantiles = df.approxQuantile(score_col, [percentile / 100.0], 0.01)
    return quantiles[0]


#load data, fit the pipeline, score every row with distance-to-centroid, then take the top 2% by that distance as anomalies
#returns the full scored df, the anomalies subset, and a metrics dict for the dashboard
def run_mllib_pipeline(spark):
    start_time = time.time()

    df = load_curated_data(spark)
    feature_cols = get_available_feature_cols(df)

    #cast to double and fill nulls so the assembler doesn't choke
    for c in feature_cols:
        df = df.withColumn(c, col(c).cast("double"))
    df = df.fillna(0, subset=feature_cols)

    pipeline = build_pipeline(feature_cols)
    print("\nTraining KMeans pipeline (VectorAssembler -> StandardScaler -> KMeans)...")
    pipeline_model = pipeline.fit(df)
    kmeans_model = pipeline_model.stages[-1]

    df = pipeline_model.transform(df)
    df = add_distance_to_centroid(df, kmeans_model)

    threshold = get_percentile_threshold(df, "anomaly_score", ANOMALY_PERCENTILE)
    print(f"   Anomaly threshold (98th percentile distance): {threshold:.4f}")

    anomalies_df = df.filter(col("anomaly_score") >= threshold)
    n_anomalies = anomalies_df.count()
    n_total = df.count()
    elapsed = time.time() - start_time

    from pyspark.sql.functions import min as spark_min, max as spark_max, mean as spark_mean
    stats_row = df.agg(
        spark_min("anomaly_score").alias("min_score"),
        spark_max("anomaly_score").alias("max_score"),
        spark_mean("anomaly_score").alias("mean_score"),
    ).collect()[0]

    metrics = {
        "model": "KMeans (MLlib)",
        "runtime_seconds": round(elapsed, 2),
        "total_records": n_total,
        "anomalies_detected": n_anomalies,
        "anomaly_rate_pct": round(100 * n_anomalies / n_total, 2),
        "score_min": round(stats_row["min_score"], 4),
        "score_max": round(stats_row["max_score"], 4),
        "score_mean": round(stats_row["mean_score"], 4),
        "threshold_98pct": round(threshold, 4),
        "k": KMEANS_K,
    }

    print(f"\nMLlib model trained in {elapsed:.1f}s")
    print(f"   Total records: {n_total:,}")
    print(f"   Anomalies detected: {n_anomalies:,} ({metrics['anomaly_rate_pct']}%)")
    print(f"   Score range: [{metrics['score_min']:.4f}, {metrics['score_max']:.4f}]")

    return df, anomalies_df, metrics


#write anomalies to one CSV file (same columns as the sklearn output) so the dashboard can load it for the comparison view
#spark writes to a directory so we coalesce to one part file then move it to the final path
def save_anomalies_mllib(anomalies_df):
    print("\nSaving MLlib detected anomalies...")
    os.makedirs(MODELS_DIR, exist_ok=True)

    available_output = [c for c in OUTPUT_COLS if c in anomalies_df.columns]
    out = anomalies_df.select(available_output)

    tmp_dir = ANOMALIES_OUTPUT_MLLIB + ".tmp"
    out.coalesce(1).write.mode("overwrite").option("header", "true").csv(tmp_dir)
    part_files = glob.glob(os.path.join(tmp_dir, "part-*.csv"))
    if part_files:
        shutil.move(part_files[0], ANOMALIES_OUTPUT_MLLIB)
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)

    size_kb = os.path.getsize(ANOMALIES_OUTPUT_MLLIB) / 1024
    print(f"Saved to {ANOMALIES_OUTPUT_MLLIB} ({size_kb:.0f} KB)")
    return out


#dump runtime and counts to JSON so the dashboard can show sklearn vs MLlib side by side
def save_metrics(metrics):
    with open(MLIB_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {MLIB_METRICS_PATH}")


#quick console summary: how many anomalies, how many servers, and a sample of the worst by score
def preview_anomalies(anomalies_df):
    print("\n" + "=" * 60)
    print("MLlib ANOMALY DETECTION RESULTS")
    print("=" * 60)
    n = anomalies_df.count()
    affected = anomalies_df.select("server_id").distinct().count()
    print(f"\nTotal anomalies: {n:,}")
    print(f"Affected servers: {affected}")
    print("\nSample (top 5 by anomaly_score):")
    anomalies_df.orderBy(col("anomaly_score").desc()).select(
        "timestamp", "server_id", "cpu", "anomaly_score"
    ).show(5, truncate=False)


if __name__ == "__main__":
    print("Starting MLlib Anomaly Detection")
    print("=" * 60)

    spark = create_spark_session()
    try:
        df, anomalies_df, metrics = run_mllib_pipeline(spark)
        save_anomalies_mllib(anomalies_df)
        save_metrics(metrics)
        preview_anomalies(anomalies_df)
    finally:
        spark.stop()

    print("\n" + "=" * 60)
    print("MLlib ANOMALY DETECTION COMPLETE!")
    print("=" * 60)
    print(f"\nAnomalies: {ANOMALIES_OUTPUT_MLLIB}")
    print(f"Metrics: {MLIB_METRICS_PATH}")
    print("Next step: Run 'streamlit run dashboard.py' to compare with sklearn model")
