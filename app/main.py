"""
app/main.py
-----------
Main Streamlit entry point for Research Copilot.

Run with:
    streamlit run app/main.py

Navigation:
    - Chat: Conversational interface with RAG + GPT-4o
    - Papers: Browse and search the paper catalog
    - Dashboard: Visualizations and strategy comparison
"""

import sys
from pathlib import Path

# Ensure project root is on the Python path
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from dotenv import load_dotenv

# Load .env
load_dotenv(ROOT / ".env")

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Copilot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Navigation ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 Research Copilot")
    st.caption("Academic Paper Assistant — RAG + GPT-4o")
    st.divider()

    page = st.radio(
        "Navigation",
        options=["Chat", "Papers", "Dashboard"],
        index=0,
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Powered by ChromaDB + OpenAI")

# ── Route to pages ─────────────────────────────────────────────────────────
if page == "Chat":
    from app.chat import render_chat_page
    render_chat_page()

elif page == "Papers":
    from app.paper_browser import render_paper_browser
    render_paper_browser()

elif page == "Dashboard":
    from app.visualizations import render_dashboard
    render_dashboard()
