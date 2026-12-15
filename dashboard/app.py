"""Streamlit dashboard for regression test results."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="ROS Regression Lab Dashboard",
    page_icon="🤖",
    layout="wide",
)


@st.cache_data
def load_results(results_dir: str = "results") -> pd.DataFrame:
    """Load all run records from results directory."""
    records = []
    results_path = Path(results_dir)

    for json_file in results_path.rglob("run_record.json"):
        try:
            with open(json_file) as f:
                record = json.load(f)
            records.append(record)
        except Exception:
            pass

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data
def load_comparisons(results_dir: str = "results") -> list[dict]:
    """Load all comparison reports."""
    comparisons = []
    results_path = Path(results_dir)

    for json_file in results_path.rglob("comparison_*.json"):
        try:
            with open(json_file) as f:
                comp = json.load(f)
            comparisons.append(comp)
        except Exception:
            pass

    return comparisons


def main():
    st.title("🤖 ROS Regression Lab Dashboard")

    # Sidebar
    st.sidebar.header("Configuration")
    results_dir = st.sidebar.text_input("Results Directory", "results")
    refresh = st.sidebar.button("Refresh Data")

    if refresh:
        st.cache_data.clear()

    # Load data
    df = load_results(results_dir)
    comparisons = load_comparisons(results_dir)

    if df.empty:
        st.warning("No run data found. Run a suite first.")
        return

    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Runs", len(df))
    with col2:
        st.metric("Successful Runs", df["success"].sum())
    with col3:
        st.metric("Success Rate", f"{df['success'].mean()*100:.1f}%")
    with col4:
        st.metric("Unique Scenarios", df["scenario_name"].nunique())

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Run History", "Metric Trends", "Comparisons", "Clusters"])

    with tab1:
        st.header("Run History")
        # Filters
        col1, col2 = st.columns(2)
        with col1:
            scenarios = st.multiselect(
                "Scenarios",
                df["scenario_name"].unique(),
                default=df["scenario_name"].unique(),
            )
        with col2:
            seeds = st.multiselect(
                "Seeds",
                sorted(df["seed"].unique()),
                default=sorted(df["seed"].unique()),
            )

        filtered = df[
            df["scenario_name"].isin(scenarios) &
            df["seed"].isin(seeds)
        ].sort_values("timestamp", ascending=False)

        # Display table
        display_cols = ["run_id", "scenario_name", "seed", "success", "duration_sec", "timestamp"]
        st.dataframe(filtered[display_cols], use_container_width=True)

    with tab2:
        st.header("Metric Trends")

        # Select scenario
        scenario = st.selectbox("Scenario", df["scenario_name"].unique())
        scenario_df = df[df["scenario_name"] == scenario].copy()

        # Extract metrics from JSON
        metric_rows = []
        for _, row in scenario_df.iterrows():
            metrics = row.get("metrics", {})
            if metrics:
                metrics["run_id"] = row["run_id"]
                metrics["seed"] = row["seed"]
                metrics["timestamp"] = row["timestamp"]
                metric_rows.append(metrics)

        if not metric_rows:
            st.info("No metric data available for this scenario.")
        else:
            metrics_df = pd.DataFrame(metric_rows)

            # Select metric to plot
            metric_cols = [c for c in metrics_df.columns if c not in ["run_id", "seed", "timestamp"]]
            metric = st.selectbox("Metric", metric_cols)

            # Plot
            fig = px.line(
                metrics_df.sort_values("timestamp"),
                x="timestamp",
                y=metric,
                color="seed",
                markers=True,
                title=f"{metric} over time for {scenario}",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Box plot by seed
            fig2 = px.box(
                metrics_df,
                x="seed",
                y=metric,
                title=f"{metric} distribution by seed",
            )
            st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        st.header("Regression Comparisons")

        if not comparisons:
            st.info("No comparison reports found. Run with --compare-to-baseline.")
        else:
            for comp in comparisons:
                with st.expander(f"{comp['scenario_name']} - {'🔴 REGRESSION' if comp['overall_regression'] else '🟢 OK'}"):
                    st.write(f"Baseline: {comp['baseline_commit']} ({comp['n_baseline_runs']} runs)")
                    st.write(f"Candidate: {comp['candidate_commit']} ({comp['n_candidate_runs']} runs)")

                    # Metric table
                    metric_data = []
                    for metric, result in comp["metric_results"].items():
                        detail = comp["metric_details"].get(metric, {})
                        metric_data.append({
                            "Metric": metric,
                            "Result": result,
                            "Change %": detail.get("relative_change_pct", 0),
                            "Baseline CI": detail.get("baseline_ci", ["N/A", "N/A"]),
                            "Candidate CI": detail.get("candidate_ci", ["N/A", "N/A"]),
                        })

                    metric_df = pd.DataFrame(metric_data)
                    st.dataframe(metric_df, use_container_width=True)

    with tab4:
        st.header("Failure Clusters")
        st.info("Clustering view - run ML analysis to populate this tab.")


if __name__ == "__main__":
    main()
