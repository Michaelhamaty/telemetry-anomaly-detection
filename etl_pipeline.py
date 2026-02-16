#long story short: we pull in the raw CSV data, add time features and rolling windows, then write it back out as partitioned CSV
#everything in here is the "curate" step before we run anomaly detection

from pyspark.sql import SparkSession
from pyspark.sql.window import Window
from pyspark.sql.functions import (
    avg, stddev, sum as spark_sum, col, lag, 
    to_timestamp, hour, date_format, count, max as spark_max
)
import os
from config import *

#create our spark session
#configures: app name, Master (local[*]), shuffle partitions, driver memory
#local[*] means use all available cores on the machine
#shuffle partitions: controls how many partitions to create for shuffling data
#driver memory: amount of memory to allocate to the driver process
def create_spark_session():
    print("Initializing Spark Session...")
    

    spark = SparkSession.builder \
        .appName(SPARK_APP_NAME) \
        .master(SPARK_MASTER) \
        .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTITIONS)) \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    
    #keep logs from blowing up the console
    spark.sparkContext.setLogLevel("WARN")
    
    print(f"Spark Session created")
    print(f"   App Name: {SPARK_APP_NAME}")
    print(f"   Master: {SPARK_MASTER}")
    print(f"   Shuffle Partitions: {SHUFFLE_PARTITIONS}")
    
    return spark


#then load in our raw data from the csv files
#PySpark automatically understands Hive-style partitioning
#so we can just read in all the csv files in the raw data path
#and we don't need to specify the schema or header
def load_raw_data(spark):
    print(f"\nLoading raw data from {RAW_DATA_PATH}...")
    
    #spark picks up all the partition folders and reads them as one dataframe
    df = spark.read \
        .option("header", "true") \
        .option("inferSchema", "true") \
        .csv(f"{RAW_DATA_PATH}/*/data.csv")
    
    #cast timestamp so we can do time-based stuff later
    df = df.withColumn("timestamp", to_timestamp(col("timestamp")))
    
    print(f"Loaded {df.count():,} records")
    print(f"Schema:")
    df.printSchema()
    
    return df


#then add time-based features to the dataframe
#this will help us analyze the data over time
#we will add the hour and date columns to the dataframe
#the hour column will be the hour of the day
#the date column will be the date of the data
#we will use these columns to analyze the data over time
def add_time_features(df):
    print("\nAdding time-based features...")
    
    df = df \
        .withColumn("hour", hour(col("timestamp"))) \
        .withColumn("date", date_format(col("timestamp"), "yyyy-MM-dd"))
    
    print("Added: hour, date")
    return df

#then we will compute the rolling window features
#we compute the rolling average and standard deviation of the data
#and use these features to analyze the data over time
def compute_rolling_window_features(df):
    print("\nComputing Rolling Window Features...")
    print("   This is the key technique for time-series feature engineering")
    
    #window: we partition by server so each server gets its own rolling stats, order by time, and look back 5 or 15 rows
    #rowsBetween(-5, 0) means "this row plus the previous 5" so we get a 6-point window
    window_5min = Window \
        .partitionBy("server_id") \
        .orderBy("timestamp") \
        .rowsBetween(-5, 0)
    
    window_15min = Window \
        .partitionBy("server_id") \
        .orderBy("timestamp") \
        .rowsBetween(-15, 0)
    
    print("\n   Window 1: 5-minute rolling average")
    print("   - partitionBy('server_id') -> each server computed separately")
    print("   - orderBy('timestamp') -> chronological")
    print("   - rowsBetween(-5, 0) -> last 5 records + current")
    
    #rolling averages over the 5-min window
    df = df \
        .withColumn("cpu_rolling_avg", avg("cpu").over(window_5min)) \
        .withColumn("memory_rolling_avg", avg("memory").over(window_5min)) \
        .withColumn("disk_io_rolling_avg", avg("disk_io").over(window_5min)) \
        .withColumn("net_in_rolling_avg", avg("net_in").over(window_5min)) \
        .withColumn("net_out_rolling_avg", avg("net_out").over(window_5min))
    
    print("Added: cpu_rolling_avg, memory_rolling_avg, disk_io_rolling_avg, ...")
    
    #same idea but 15-minute window for std dev (picks up volatility over a bit longer stretch)
    print("\n   Window 2: 15-minute rolling std deviation")
    df = df \
        .withColumn("cpu_rolling_std", stddev("cpu").over(window_15min)) \
        .withColumn("memory_rolling_std", stddev("memory").over(window_15min)) \
        .withColumn("disk_io_rolling_std", stddev("disk_io").over(window_15min))
    
    print("Added: cpu_rolling_std, memory_rolling_std, disk_io_rolling_std")
    
    #rolling sum of errors so we can spot bursts
    df = df.withColumn("error_rolling_sum", spark_sum("error_count").over(window_5min))
    print("Added: error_rolling_sum")
    
    return df

#derived features that make it easier for the models to spot weird behavior
#ratios (cpu/memory, net in/out), error rate over the window, and how far each point is from its rolling average
def add_feature_engineering(df):
    print("\nAdding Feature Engineering...")
    
    #cpu/memory ratio: when it's high we're compute-bound, when it's whack something might be off
    df = df.withColumn("cpu_memory_ratio", col("cpu") / (col("memory") + 0.01))
    
    #network imbalance: asymmetric in/out can be a signal
    df = df.withColumn("net_in_out_ratio", col("net_in") / (col("net_out") + 0.01))
    
    #error rate over the 5-min window (we divide by 6 for the 6 rows in the window)
    df = df.withColumn("error_rate", col("error_rolling_sum") / 6.0)
    
    #deviation from rolling average: "how far from normal" is exactly what we want for anomaly detection
    df = df.withColumn("cpu_deviation", col("cpu") - col("cpu_rolling_avg"))
    df = df.withColumn("memory_deviation", col("memory") - col("memory_rolling_avg"))
    
    print("Added: cpu_memory_ratio, net_in_out_ratio, error_rate, cpu_deviation, memory_deviation")
    
    return df

#write the fully cooked dataframe back to disk, again partitioned by date
#that way downstream we can read by date or just slurp the whole thing; same layout as raw for consistency
def save_curated_dataset(df):
    print(f"\nSaving curated dataset to {CURATED_DATA_PATH}...")
    
    os.makedirs(CURATED_DATA_PATH, exist_ok=True)
    
    #partitionBy date so we get one folder per day (in prod you'd use parquet here)
    df.write \
        .mode("overwrite") \
        .partitionBy("date") \
        .option("header", "true") \
        .csv(CURATED_DATA_PATH)
    
    print(f"Saved to {CURATED_DATA_PATH}")
    
    #figure out total size for the log
    total_size = 0
    for root, dirs, files in os.walk(CURATED_DATA_PATH):
        total_size += sum(os.path.getsize(os.path.join(root, f)) for f in files if f.endswith('.csv'))
    
    print(f"Curated dataset size: {total_size / 1_024**2:.0f} MB")

#dump a small sample and some stats so we can eyeball that the pipeline did what we expect
def show_sample_results(df):
    print("\n" + "="*80)
    print("SAMPLE RESULTS - Engineered Features")
    print("="*80)
    
    sample = df.select(
        "timestamp", "server_id", "cpu", "cpu_rolling_avg", 
        "cpu_rolling_std", "cpu_deviation", "error_rolling_sum"
    ).orderBy("timestamp").limit(10)
    
    print("\nFirst 10 records with rolling features:")
    sample.show(truncate=False)
    
    print("\nFeature Statistics:")
    df.select(
        "cpu_rolling_avg", "cpu_rolling_std", 
        "cpu_memory_ratio", "error_rate"
    ).describe().show()

#quick rundown of how spark is set up so this scales when we throw more data at it
#partitioning, shuffle, windows, and why the same code runs on 1GB or 1TB
def explain_spark_optimization(spark):
    print("\n" + "="*80)
    print("="*80)
    
    print("""
1. PARTITIONING STRATEGY:
   - Data partitioned by 'date' on disk
   - PySpark only loads partitions needed for query
   - Example: Filter date='2026-02-16' -> only scans 1 folder
   
2. SHUFFLE PARTITIONS:
   - Set to 8 (low for local, would be 200+ in cluster)
   - Controls parallelism during aggregations
   - Trade-off: More partitions = more parallelism but more overhead
   
3. WINDOW FUNCTIONS:
   - partitionBy('server_id') -> each server computed independently
   - This allows parallel processing across executors
   - 1000 servers = distributable to 1000 tasks
   
4. HORIZONTAL SCALING:
   - Add more executor nodes → process more servers in parallel
   - Same code works on 1GB or 1TB dataset
   - No code changes needed!""")

#run the full pipeline: spark up, load raw, add time + rolling + derived features, save curated, then print the little explainer
def run_pipeline():
    print("Starting PySpark ETL Pipeline")
    print("="*80)
    
    spark = create_spark_session()
    df = load_raw_data(spark)
    df = add_time_features(df)
    df = compute_rolling_window_features(df)
    df = add_feature_engineering(df)
    show_sample_results(df)
    save_curated_dataset(df)
    explain_spark_optimization(spark)
    
    print("\n" + "="*80)
    print("ETL PIPELINE COMPLETE!")
    print("="*80)
    print(f"\nCurated data saved to: {CURATED_DATA_PATH}")
    print(f"Next step: Run 'python train_model.py' to detect anomalies")
    
    spark.stop()

if __name__ == "__main__":
    run_pipeline()