"""
app/paper_browser.py
--------------------
Paper browser component with search and filters.

Features:
  - Searchable paper table
  - Filter by year range, author keyword, journal
  - Paper detail view with metadata
  - Download catalog as CSV
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent.parent
CATALOG_PATH = BASE_DIR / "papers" / "paper_catalog.json"


def _load_catalog_df() -> pd.DataFrame:
    """Load paper catalog into a DataFrame."""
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
            "ID": p.get("id", ""),
            "Title": p.get("title", p.get("filename", "")),
            "Authors": "; ".join(p.get("authors", [])) if p.get("authors") else "",
            "Year": p.get("year", 0),
            "Journal": p.get("journal", ""),
            "DOI": p.get("doi", ""),
            "Keywords": ", ".join(p.get("keywords", [])),
            "Abstract": p.get("abstract", ""),
            "Filename": p.get("filename", ""),
            "Ingested": "Yes" if p.get("ingested") else "No",
            "Pages": p.get("total_pages", ""),
        })

    return pd.DataFrame(rows)


def render_paper_browser():
    """Render the paper browser page."""
    st.title("Paper Browser")
    st.caption("Browse, search, and filter the 20 indexed academic papers")

    df = _load_catalog_df()

    if df.empty:
        st.warning("No papers found in catalog. Run `python setup.py` first.")
        return

    # ── Filters sidebar ─────────────────────────────────────────────────────
    with st.sidebar:
        st.subheader("Filters")

        # Year range
        years = sorted(df["Year"].dropna().unique().astype(int).tolist())
        if years:
            year_min, year_max = st.slider(
                "Year range",
                min_value=min(years),
                max_value=max(years),
                value=(min(years), max(years)),
            )
        else:
            year_min, year_max = 2000, 2030

        # Author search
        author_filter = st.text_input("Author contains", "")

        # Journal search
        journal_filter = st.text_input("Journal contains", "")

        # Ingested filter
        ingested_filter = st.selectbox(
            "Ingestion status", ["All", "Ingested", "Not ingested"]
        )

        # Reset filters
        if st.button("Reset Filters", use_container_width=True):
            st.rerun()

    # ── Apply filters ─────────────────────────────────────────────────────────
    filtered = df.copy()
    filtered = filtered[(filtered["Year"] >= year_min) & (filtered["Year"] <= year_max)]

    if author_filter:
        filtered = filtered[
            filtered["Authors"].str.contains(author_filter, case=False, na=False)
        ]

    if journal_filter:
        filtered = filtered[
            filtered["Journal"].str.contains(journal_filter, case=False, na=False)
        ]

    if ingested_filter == "Ingested":
        filtered = filtered[filtered["Ingested"] == "Yes"]
    elif ingested_filter == "Not ingested":
        filtered = filtered[filtered["Ingested"] == "No"]

    # ── Summary metrics ───────────────────────────────────────────────────────
    cols = st.columns(4)
    cols[0].metric("Total Papers", len(df))
    cols[1].metric("Showing", len(filtered))
    cols[2].metric("Ingested", len(df[df["Ingested"] == "Yes"]))
    cols[3].metric(
        "Year Range",
        f"{df['Year'].min():.0f}–{df['Year'].max():.0f}" if not df.empty else "N/A"
    )

    st.divider()

    # ── Paper table ───────────────────────────────────────────────────────────
    st.subheader(f"Papers ({len(filtered)})")

    display_cols = ["Title", "Authors", "Year", "Journal", "Ingested"]
    st.dataframe(
        filtered[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Title": st.column_config.TextColumn("Title", width="large"),
            "Year": st.column_config.NumberColumn("Year", format="%d"),
        },
    )

    # ── Paper detail view ─────────────────────────────────────────────────────
    st.divider()
    st.subheader("Paper Detail")

    titles = ["Select a paper..."] + filtered["Title"].tolist()
    selected_title = st.selectbox("View paper details", titles)

    if selected_title != "Select a paper...":
        row = filtered[filtered["Title"] == selected_title].iloc[0]

        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown(f"### {row['Title']}")
            st.markdown(f"**Authors:** {row['Authors']}")
            st.markdown(f"**Year:** {row['Year']}")
            if row["Journal"]:
                st.markdown(f"**Journal:** {row['Journal']}")
            if row["DOI"]:
                st.markdown(f"**DOI:** [{row['DOI']}](https://doi.org/{row['DOI']})")
            if row["Keywords"]:
                st.markdown(f"**Keywords:** {row['Keywords']}")
        with col2:
            st.metric("Pages", row.get("Pages", "N/A"))
            st.metric("Indexed", row["Ingested"])
            st.markdown(f"**File:** `{row['Filename']}`")

        if row["Abstract"]:
            with st.expander("Abstract"):
                st.write(row["Abstract"])

    # ── Export ────────────────────────────────────────────────────────────────
    st.divider()
    csv = filtered.drop(columns=["Abstract"]).to_csv(index=False)
    st.download_button(
        "Download filtered catalog (CSV)",
        data=csv,
        file_name="paper_catalog_filtered.csv",
        mime="text/csv",
        use_container_width=True,
    )
