"""
Synthetic Telemetry Data Generator
Simulates 1000 servers sending metrics every minute for 48 hours
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
from config import *

def generate_telemetry_data():
    """
    Generate synthetic server telemetry data with injected anomalies
    
    Returns:
        pd.DataFrame: Telemetry data with columns [timestamp, server_id, cpu, memory, disk_io, net_in, net_out, temp, error_count]
    """
    print(f"🔄 Generating data for {N_SERVERS} servers over {HOURS} hours...")
    
    rows = []
    start_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    total_records = N_SERVERS * HOURS * MINUTES_PER_HOUR
    
    for server_id in range(N_SERVERS):
        # Each server has slightly different baseline (server personality)
        server_cpu_baseline = np.random.uniform(40, 60)
        server_mem_baseline = np.random.uniform(50, 70)
        
        for minute in range(HOURS * MINUTES_PER_HOUR):
            timestamp = start_time + timedelta(minutes=minute)
            
            # Generate normal metrics with some natural variation
            cpu = np.random.normal(server_cpu_baseline, METRICS_CONFIG['cpu']['std'])
            memory = np.random.normal(server_mem_baseline, METRICS_CONFIG['memory']['std'])
            disk_io = np.random.normal(METRICS_CONFIG['disk_io']['mean'], METRICS_CONFIG['disk_io']['std'])
            net_in = np.random.normal(METRICS_CONFIG['net_in']['mean'], METRICS_CONFIG['net_in']['std'])
            net_out = np.random.normal(METRICS_CONFIG['net_out']['mean'], METRICS_CONFIG['net_out']['std'])
            temperature = np.random.normal(METRICS_CONFIG['temperature']['mean'], METRICS_CONFIG['temperature']['std'])
            error_count = max(0, int(np.random.normal(METRICS_CONFIG['error_count']['mean'], METRICS_CONFIG['error_count']['std'])))
            
            # Inject anomalies randomly
            if np.random.rand() < ANOMALY_INJECTION_RATE:
                anomaly_type = np.random.choice(['cpu_spike', 'memory_leak', 'disk_surge', 'error_burst'])
                
                if anomaly_type == 'cpu_spike':
                    cpu += METRICS_CONFIG['cpu']['anomaly_spike']
                elif anomaly_type == 'memory_leak':
                    # Gradual memory increase over time
                    memory += (minute % 100) * METRICS_CONFIG['memory']['anomaly_leak']
                elif anomaly_type == 'disk_surge':
                    disk_io += METRICS_CONFIG['disk_io']['anomaly_surge']
                elif anomaly_type == 'error_burst':
                    error_count += METRICS_CONFIG['error_count']['anomaly_burst']
            
            # Ensure realistic bounds
            cpu = np.clip(cpu, 0, 100)
            memory = np.clip(memory, 0, 100)
            disk_io = max(0, disk_io)
            net_in = max(0, net_in)
            net_out = max(0, net_out)
            temperature = max(0, temperature)
            
            rows.append([
                timestamp,
                server_id,
                round(cpu, 2),
                round(memory, 2),
                round(disk_io, 2),
                round(net_in, 2),
                round(net_out, 2),
                round(temperature, 2),
                error_count
            ])
        
        # Progress indicator
        if (server_id + 1) % 100 == 0:
            print(f"  ✓ Generated data for {server_id + 1}/{N_SERVERS} servers")
    
    df = pd.DataFrame(rows, columns=[
        'timestamp', 'server_id', 'cpu', 'memory', 'disk_io', 
        'net_in', 'net_out', 'temperature', 'error_count'
    ])
    
    print(f"✅ Generated {len(df):,} records ({len(df) / 1_000_000:.2f}M rows)")
    print(f"📊 Data size: ~{df.memory_usage(deep=True).sum() / 1_024**2:.0f} MB in memory")
    
    return df

def save_as_parquet(df):
    """
    Save DataFrame as partitioned CSV files (simulating Parquet partitioning)
    Partition by date for efficient querying
    
    Note: In production with pyarrow installed, you'd use:
    df.to_parquet(path, partition_cols=['date'], engine='pyarrow')
    """
    print("\n💾 Saving as partitioned CSV (simulating Parquet structure)...")
    
    # Add date column for partitioning
    df['date'] = pd.to_datetime(df['timestamp']).dt.date.astype(str)
    
    # Create directory
    os.makedirs(RAW_DATA_PATH, exist_ok=True)
    
    # Partition by date (each date gets its own file)
    total_size = 0
    for date in df['date'].unique():
        date_df = df[df['date'] == date]
        date_path = os.path.join(RAW_DATA_PATH, f"date={date}")
        os.makedirs(date_path, exist_ok=True)
        
        file_path = os.path.join(date_path, "data.csv")
        date_df.drop('date', axis=1).to_csv(file_path, index=False)
        
        file_size = os.path.getsize(file_path)
        total_size += file_size
        print(f"  ✓ {date}: {len(date_df):,} records → {file_size / 1_024**2:.1f} MB")
    
    print(f"\n✅ Saved to {RAW_DATA_PATH}")
    print(f"📁 Total disk size: {total_size / 1_024**2:.0f} MB")
    print(f"🗜️  Structure: date=YYYY-MM-DD/data.csv (Hive-style partitioning)")
    print(f"\n💡 Interview Note: This is Hive-style partitioning - same structure PySpark uses for Parquet!")

def preview_data(df):
    """Show summary statistics and sample data"""
    print("\n" + "="*60)
    print("📈 DATA PREVIEW")
    print("="*60)
    
    print("\n🔢 Dataset Shape:")
    print(f"   Rows: {len(df):,}")
    print(f"   Columns: {len(df.columns)}")
    
    print("\n📊 Sample Records (first 5):")
    print(df.head())
    
    print("\n📈 Summary Statistics:")
    print(df.describe())
    
    print("\n🚨 Anomaly Check:")
    # Simple threshold-based anomaly detection for validation
    high_cpu = (df['cpu'] > 90).sum()
    high_memory = (df['memory'] > 90).sum()
    high_errors = (df['error_count'] > 10).sum()
    
    total_potential_anomalies = high_cpu + high_memory + high_errors
    print(f"   High CPU (>90%): {high_cpu:,} records")
    print(f"   High Memory (>90%): {high_memory:,} records")
    print(f"   High Errors (>10): {high_errors:,} records")
    print(f"   Total potential anomalies: {total_potential_anomalies:,} ({100*total_potential_anomalies/len(df):.2f}%)")

if __name__ == "__main__":
    print("🚀 Starting Telemetry Data Generation")
    print("="*60)
    
    # Generate data
    df = generate_telemetry_data()
    
    # Preview data
    preview_data(df)
    
    # Save as Parquet
    save_as_parquet(df)
    
    print("\n" + "="*60)
    print("✅ DATA GENERATION COMPLETE!")
    print("="*60)
    print(f"\n📂 Next step: Run 'python etl_pipeline.py' to process the data")