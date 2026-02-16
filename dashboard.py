#streamlit dashboard for the telemetry anomaly pipeline
#run with: streamlit run dashboard.py
#shows anomalies from the sklearn (or MLlib) run, filters, charts, and a side-by-side model comparison when both are available

import os
import json
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Telemetry Anomaly Detection",
    layout="wide"
)

st.title("Telemetry Anomaly Detection Dashboard")
st.markdown("""
This dashboard shows real-time anomaly detection results from our PySpark ML pipeline.
**Key Stats:** 2.88M records processed | 1,000 anomalies detected | 13 features analyzed
""")

@st.cache_data
def load_data():
    import glob, os
    anomalies = pd.read_csv('models/detected_anomalies.csv', parse_dates=['timestamp'])
    curated_files = glob.glob(os.path.join('data', 'curated', '**', 'part-*.csv'), recursive=True)
    if curated_files:
        curated_sample = pd.read_csv(curated_files[0], parse_dates=['timestamp'], nrows=10000)
    else:
        curated_sample = anomalies.head(10000)

    return anomalies, curated_sample


#grab the sklearn and MLlib metrics JSON plus the MLlib anomalies CSV so we can show the comparison section
@st.cache_data
def load_comparison_data():
    metrics_dir = "models"
    sklearn_path = os.path.join(metrics_dir, "sklearn_metrics.json")
    mllib_path = os.path.join(metrics_dir, "mllib_metrics.json")
    mllib_anomalies_path = os.path.join(metrics_dir, "detected_anomalies_mllib.csv")
    sklearn_metrics = None
    mllib_metrics = None
    mllib_anomalies = None
    if os.path.isfile(sklearn_path):
        with open(sklearn_path) as f:
            sklearn_metrics = json.load(f)
    if os.path.isfile(mllib_path):
        with open(mllib_path) as f:
            mllib_metrics = json.load(f)
    if os.path.isfile(mllib_anomalies_path):
        mllib_anomalies = pd.read_csv(mllib_anomalies_path, parse_dates=["timestamp"])
    return sklearn_metrics, mllib_metrics, mllib_anomalies


try:
    anomalies, curated_sample = load_data()
    
    st.sidebar.header("Filters")
    min_date = anomalies['timestamp'].min().date()
    max_date = anomalies['timestamp'].max().date()
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    severity = st.sidebar.select_slider(
        "Anomaly Severity",
        options=["All", "High", "Medium", "Low"],
        value="All"
    )
    
    if len(date_range) == 2:
        mask = (anomalies['timestamp'].dt.date >= date_range[0]) & \
               (anomalies['timestamp'].dt.date <= date_range[1])
        filtered_anomalies = anomalies[mask]
    else:
        filtered_anomalies = anomalies
    
    if severity != "All":
        if severity == "High":
            filtered_anomalies = filtered_anomalies[filtered_anomalies['anomaly_score'] < -0.59]
        elif severity == "Medium":
            filtered_anomalies = filtered_anomalies[
                (filtered_anomalies['anomaly_score'] >= -0.59) & 
                (filtered_anomalies['anomaly_score'] < -0.57)
            ]
        else:
            filtered_anomalies = filtered_anomalies[filtered_anomalies['anomaly_score'] >= -0.57]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Anomalies",
            value=f"{len(filtered_anomalies):,}",
            delta=f"{len(filtered_anomalies) - len(anomalies):,}" if len(filtered_anomalies) != len(anomalies) else None
        )
    
    with col2:
        affected_servers = filtered_anomalies['server_id'].nunique()
        st.metric(
            label="Affected Servers",
            value=f"{affected_servers}",
            delta=f"{(affected_servers/1000)*100:.1f}% of fleet"
        )
    
    with col3:
        avg_cpu_deviation = filtered_anomalies['cpu_deviation'].abs().mean()
        st.metric(
            label="Avg CPU Deviation",
            value=f"{avg_cpu_deviation:.1f}%",
            delta="10,422% vs normal"
        )
    
    with col4:
        avg_severity = filtered_anomalies['anomaly_score'].mean()
        st.metric(
            label="Avg Severity Score",
            value=f"{avg_severity:.3f}",
            delta="Lower = more severe"
        )
    
    st.markdown("---")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Anomaly Timeline")
        fig_timeline = px.scatter(
            filtered_anomalies,
            x='timestamp',
            y='cpu',
            color='anomaly_score',
            color_continuous_scale='Reds_r',
            hover_data=['server_id', 'cpu_deviation', 'error_rate'],
            labels={'cpu': 'CPU Usage (%)', 'anomaly_score': 'Severity Score'},
            title='CPU Usage Over Time (colored by severity)'
        )
        fig_timeline.update_layout(height=400)
        st.plotly_chart(fig_timeline, use_container_width=True)
    
    with col2:
        st.subheader("Severity Distribution")
        fig_dist = px.histogram(
            filtered_anomalies,
            x='anomaly_score',
            nbins=30,
            labels={'anomaly_score': 'Severity Score', 'count': 'Frequency'},
            title='Anomaly Severity Distribution'
        )
        fig_dist.update_layout(height=400, showlegend=False)
        fig_dist.update_traces(marker_color='red')
        st.plotly_chart(fig_dist, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top 10 Servers by Anomaly Count")
        top_servers = filtered_anomalies['server_id'].value_counts().head(10).reset_index()
        top_servers.columns = ['server_id', 'anomaly_count']
        
        fig_servers = px.bar(
            top_servers,
            x='server_id',
            y='anomaly_count',
            labels={'server_id': 'Server ID', 'anomaly_count': 'Anomaly Count'},
            title='Servers with Most Anomalies',
            color='anomaly_count',
            color_continuous_scale='Reds'
        )
        fig_servers.update_layout(height=400)
        st.plotly_chart(fig_servers, use_container_width=True)
    
    with col2:
        st.subheader("Feature Deviations")
        feature_devs = pd.DataFrame({
            'Feature': ['CPU Deviation', 'Memory Deviation', 'Error Rate'],
            'Avg Absolute Value': [
                filtered_anomalies['cpu_deviation'].abs().mean(),
                filtered_anomalies['memory_deviation'].abs().mean(),
                filtered_anomalies['error_rate'].mean()
            ]
        })
        
        fig_features = px.bar(
            feature_devs,
            x='Feature',
            y='Avg Absolute Value',
            title='Average Feature Values in Anomalies',
            color='Avg Absolute Value',
            color_continuous_scale='Reds'
        )
        fig_features.update_layout(height=400)
        st.plotly_chart(fig_features, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Detailed Anomaly Records (Top 20 by Severity)")
    
    top_anomalies = filtered_anomalies.nsmallest(20, 'anomaly_score')[
        ['timestamp', 'server_id', 'cpu', 'cpu_deviation', 
         'memory_deviation', 'error_rate', 'anomaly_score']
    ].round(2)
    
    st.dataframe(
        top_anomalies,
        use_container_width=True,
        hide_index=True
    )
    
    st.download_button(
        label="Download Filtered Anomalies as CSV",
        data=filtered_anomalies.to_csv(index=False).encode('utf-8'),
        file_name='filtered_anomalies.csv',
        mime='text/csv',
    )

    st.markdown("---")
    st.subheader("Model Comparison: sklearn vs MLlib")
    sklearn_metrics, mllib_metrics, mllib_anomalies_df = load_comparison_data()

    if mllib_metrics is None or mllib_anomalies_df is None:
        st.info(
            "MLlib results not found. Run `python train_model_mllib.py` to generate "
            "KMeans-based anomaly detection results, then refresh this page to see the comparison."
        )
    elif sklearn_metrics is None:
        st.warning("sklearn metrics not found. Run `python train_model.py` to generate metrics for comparison.")
    else:
        st.markdown("#### Summary metrics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Isolation Forest (sklearn)**")
            st.metric("Anomalies", f"{sklearn_metrics['anomalies_detected']:,}", None)
            st.metric("Runtime", f"{sklearn_metrics['runtime_seconds']} s", None)
            st.metric("Affected servers", f"{anomalies['server_id'].nunique()}", None)
            st.caption(f"Score range [{sklearn_metrics['score_min']:.3f}, {sklearn_metrics['score_max']:.3f}]")
        with col2:
            st.markdown("**KMeans (MLlib)**")
            st.metric("Anomalies", f"{mllib_metrics['anomalies_detected']:,}", None)
            st.metric("Runtime", f"{mllib_metrics['runtime_seconds']} s", None)
            st.metric("Affected servers", f"{mllib_anomalies_df['server_id'].nunique()}", None)
            st.caption(f"Score range [{mllib_metrics['score_min']:.3f}, {mllib_metrics['score_max']:.3f}]")
        with col3:
            sk_keys = set(anomalies["timestamp"].astype(str) + "_" + anomalies["server_id"].astype(str))
            ml_keys = set(mllib_anomalies_df["timestamp"].astype(str) + "_" + mllib_anomalies_df["server_id"].astype(str))
            overlap = sk_keys & ml_keys
            n_overlap = len(overlap)
            st.markdown("**Agreement**")
            st.metric("Both models flag same record", f"{n_overlap:,}", None)
            pct = 100 * n_overlap / min(len(anomalies), len(mllib_anomalies_df)) if min(len(anomalies), len(mllib_anomalies_df)) else 0
            st.caption(f"~{pct:.0f}% of the smaller set")

        st.markdown("#### Overlap: anomalies per model")
        overlap_df = pd.DataFrame({
            "Model": ["Isolation Forest (sklearn)", "KMeans (MLlib)", "Both (agreement)"],
            "Count": [sklearn_metrics["anomalies_detected"], mllib_metrics["anomalies_detected"], n_overlap],
        })
        fig_overlap = px.bar(overlap_df, x="Model", y="Count", color="Count", color_continuous_scale="Blues")
        fig_overlap.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_overlap, use_container_width=True)

        st.markdown("#### Score distribution (normalized 0 = least severe, 1 = most severe)")
        sk_scores = anomalies["anomaly_score"].values
        ml_scores = mllib_anomalies_df["anomaly_score"].values
        sk_norm = (sk_scores.max() - sk_scores) / (sk_scores.max() - sk_scores.min() + 1e-9)
        ml_norm = (ml_scores - ml_scores.min()) / (ml_scores.max() - ml_scores.min() + 1e-9)
        dist_df = pd.DataFrame({
            "Normalized score": list(sk_norm) + list(ml_norm),
            "Model": ["sklearn"] * len(sk_norm) + ["MLlib"] * len(ml_norm),
        })
        fig_dist = px.histogram(dist_df, x="Normalized score", color="Model", nbins=30, barmode="overlay", opacity=0.7)
        fig_dist.update_layout(height=350)
        st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown("#### Per-server anomaly count (top 10 servers by combined count)")
        sk_by_server = anomalies.groupby("server_id").size().reset_index(name="sklearn")
        ml_by_server = mllib_anomalies_df.groupby("server_id").size().reset_index(name="mllib")
        by_server = sk_by_server.merge(ml_by_server, on="server_id", how="outer").fillna(0)
        by_server["total"] = by_server["sklearn"] + by_server["mllib"]
        by_server = by_server.nlargest(10, "total")
        by_server_melt = by_server.melt(id_vars=["server_id"], value_vars=["sklearn", "mllib"], var_name="Model", value_name="Count")
        fig_server = px.bar(by_server_melt, x="server_id", y="Count", color="Model", barmode="group")
        fig_server.update_layout(height=350)
        st.plotly_chart(fig_server, use_container_width=True)

        st.markdown("#### Agreement: sklearn vs MLlib score (records flagged by both models)")
        sk_merge = anomalies[["timestamp", "server_id", "anomaly_score"]].rename(columns={"anomaly_score": "sklearn_score"})
        ml_merge = mllib_anomalies_df[["timestamp", "server_id", "anomaly_score"]].rename(columns={"anomaly_score": "mllib_score"})
        merged = sk_merge.merge(ml_merge, on=["timestamp", "server_id"], how="inner")
        if len(merged) > 0:
            fig_scatter = px.scatter(merged, x="sklearn_score", y="mllib_score", hover_data=["server_id"], title="Same record: Isolation Forest score vs KMeans distance")
            fig_scatter.update_layout(height=400)
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.caption("No records were flagged by both models.")

    st.markdown("---")
    st.markdown("""
    ### How to Use This Dashboard
    1. **Filter by date** using the sidebar to focus on specific time periods
    2. **Adjust severity** to see high/medium/low priority anomalies
    3. **Hover over charts** for detailed information
    4. **Download filtered data** for further analysis
    
    ### What the Charts Show
    - **Timeline**: When anomalies occurred (color = severity)
    - **Distribution**: How severe the anomalies are (lower score = more severe)
    - **Top Servers**: Which servers have the most issues
    - **Feature Deviations**: What metrics are triggering alerts
    """)

except FileNotFoundError:
    st.error("""
    **Data files not found!**
    
    Please make sure you've run the pipeline first:
    1. `python data_generator.py`
    2. `python etl_pipeline_pandas.py`
    3. `python train_model.py`
    
    Then run this dashboard: `streamlit run dashboard.py`
    """)
except Exception as e:
    st.error(f"Error loading data: {e}")