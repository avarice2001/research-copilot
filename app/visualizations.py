"""
app/visualizations.py
---------------------
Dashboard with visualizations for Research Copilot.

Charts:
  1. Papers by year (bar chart)
  2. Papers by journal/venue (bar chart)
  3. Prompt strategy comparison: latency (bar)
  4. Prompt strategy comparison: token usage (bar)
  5. Collection statistics
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.vectorstore import get_collection_stats

BASE_DIR = Path(__file__).parent.parent
CATALOG_PATH = BASE_DIR / "papers" / "paper_catalog.json"


def _load_catalog_df():
    if not CATALOG_PATH.exists():
        return pd.DataFrame()
    with open(CATALOG_PATH, encoding="utf-8") as f:
        catalog = json.load(f)
    papers = catalog.get("papers", [])
    if not papers:
        return pd.DataFrame()
    rows = []
    for p in papers:
        rows.append({
            "Title": p.get("title", p.get("filename", "")),
            "Authors": "; ".join(p.get("authors", [])) if p.get("authors") else "Unknown",
            "Year": int(p.get("year", 0)),
            "Journal": p.get("journal", "Unknown"),
            "Ingested": p.get("ingested", False),
        })
    return pd.DataFrame(rows)


def render_dashboard():
    """Render the visualizations dashboard."""
    st.title("Dashboard")
    st.caption("Collection statistics and prompt strategy performance")

    # ── Collection Stats ──────────────────────────────────────────────────────
    st.subheader("Collection Statistics")
    try:
        stats = get_collection_stats()
        cols = st.columns(3)
        cols[0].metric("Total Chunks", stats["total_chunks"])
        cols[1].metric("Papers Indexed", stats["total_papers"])
        cols[2].metric(
            "Avg Chunks/Paper",
            round(stats["total_chunks"] / max(stats["total_papers"], 1))
        )
    except Exception as e:
        st.info(f"Collection not yet initialized. Run `python setup.py` first. ({e})")
        stats = {}

    st.divider()

    # ── Paper catalog charts ──────────────────────────────────────────────────
    df = _load_catalog_df()

    if not df.empty:
        col1, col2 = st.columns(2)

        # Chart 1: Papers by year
        with col1:
            st.subheader("Papers by Year")
            year_counts = df["Year"].value_counts().sort_index().reset_index()
            year_counts.columns = ["Year", "Count"]
            fig1 = px.bar(
                year_counts,
                x="Year",
                y="Count",
                title="Publication Year Distribution",
                color="Count",
                color_continuous_scale="Blues",
                labels={"Year": "Year", "Count": "Papers"},
            )
            fig1.update_layout(
                showlegend=False,
                height=350,
                xaxis=dict(tickmode="linear", dtick=1),
            )
            st.plotly_chart(fig1, use_container_width=True)

        # Chart 2: Papers by journal
        with col2:
            st.subheader("Papers by Journal")
            journal_counts = (
                df["Journal"]
                .replace("", "Unknown")
                .fillna("Unknown")
                .value_counts()
                .head(10)
                .reset_index()
            )
            journal_counts.columns = ["Journal", "Count"]
            fig2 = px.bar(
                journal_counts,
                x="Count",
                y="Journal",
                orientation="h",
                title="Top Journals/Venues",
                color="Count",
                color_continuous_scale="Greens",
            )
            fig2.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig2, use_container_width=True)

        # Ingestion status pie
        st.subheader("Ingestion Status")
        ingested_counts = df["Ingested"].map({True: "Ingested", False: "Pending"}).value_counts()
        fig3 = px.pie(
            values=ingested_counts.values,
            names=ingested_counts.index,
            title="Papers Indexed in ChromaDB",
            color_discrete_map={"Ingested": "#2ecc71", "Pending": "#e74c3c"},
        )
        fig3.update_layout(height=300)
        st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # ── Prompt Strategy Comparison ─────────────────────────────────────────────
    st.subheader("Prompt Strategy Performance Comparison")

    metrics_history = st.session_state.get("metrics_history", [])

    if not metrics_history:
        st.info(
            "No performance data yet. Ask questions in the Chat tab to generate metrics. "
            "Try the same question with different strategies to compare!"
        )
    else:
        metrics_df = pd.DataFrame(metrics_history)

        col1, col2 = st.columns(2)

        # Latency by strategy
        with col1:
            avg_latency = (
                metrics_df.groupby("strategy")["latency"]
                .mean()
                .reset_index()
                .rename(columns={"latency": "Avg Latency (s)"})
            )
            fig4 = px.bar(
                avg_latency,
                x="strategy",
                y="Avg Latency (s)",
                title="Average Latency by Strategy",
                color="strategy",
            )
            fig4.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig4, use_container_width=True)

        # Token usage by strategy
        with col2:
            avg_tokens = (
                metrics_df.groupby("strategy")["total_tokens"]
                .mean()
                .reset_index()
                .rename(columns={"total_tokens": "Avg Tokens"})
            )
            fig5 = px.bar(
                avg_tokens,
                x="strategy",
                y="Avg Tokens",
                title="Average Token Usage by Strategy",
                color="strategy",
            )
            fig5.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig5, use_container_width=True)

        # Detailed metrics table
        st.subheader("Session Metrics Log")
        display_cols = ["question", "strategy", "total_tokens", "latency"]
        st.dataframe(
            metrics_df[display_cols].rename(columns={
                "question": "Question",
                "strategy": "Strategy",
                "total_tokens": "Total Tokens",
                "latency": "Latency (s)",
            }),
            use_container_width=True,
            hide_index=True,
        )

        # Export
        csv = metrics_df.to_csv(index=False)
        st.download_button(
            "Export metrics to CSV",
            data=csv,
            file_name="strategy_comparison.csv",
            mime="text/csv",
        )
