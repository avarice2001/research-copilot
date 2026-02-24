"""
app/chat.py
-----------
Chat interface component for Research Copilot.

Features:
  - Conversational UI with st.session_state memory
  - Prompt strategy selector (1-4)
  - APA citations in collapsible expanders
  - Token usage and latency metrics
  - Chunk size configuration (256 / 1024 tokens)
"""

import streamlit as st

from src.retrieval import retrieve
from src.generation import generate_response, build_history
from src.vectorstore import collection_exists
from prompts import STRATEGY_NAMES, STRATEGY_DESCRIPTIONS


def render_chat_page():
    """Render the chat interface."""
    st.title("Research Copilot")
    st.caption("Ask questions about 20 academic papers using RAG + GPT-4o")

    if not collection_exists():
        st.warning(
            "No papers indexed yet. Run `python setup.py` to ingest your papers first.",
            icon="⚠️"
        )
        st.stop()

    # ── Sidebar controls ────────────────────────────────────────────────────
    with st.sidebar:
        st.subheader("Settings")

        strategy = st.selectbox(
            "Prompt Strategy",
            options=[1, 2, 3, 4],
            format_func=lambda x: f"Strategy {x}: {STRATEGY_NAMES[x]}",
            key="strategy_selector",
        )
        st.caption(STRATEGY_DESCRIPTIONS[strategy])

        st.divider()

        chunk_size = st.radio(
            "Chunk Size (retrieval)",
            options=[256, 1024],
            index=0,
            help="256 tokens: precise factual answers. 1024 tokens: complex reasoning.",
        )

        top_k = st.slider("Retrieved chunks (top-k)", min_value=2, max_value=10, value=5)

        st.divider()

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.metrics_history = []
            st.rerun()

    # ── Initialize session state ─────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "metrics_history" not in st.session_state:
        st.session_state.metrics_history = []

    # ── Display conversation history ─────────────────────────────────────────
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show citations for assistant messages
            if msg["role"] == "assistant" and msg.get("citations"):
                with st.expander(f"References ({len(msg['citations'])} sources)"):
                    for citation in msg["citations"]:
                        st.markdown(f"- {citation}")

            # Show metrics for assistant messages
            if msg["role"] == "assistant" and msg.get("metrics"):
                m = msg["metrics"]
                cols = st.columns(3)
                cols[0].metric("Tokens", m.get("total_tokens", 0))
                cols[1].metric("Latency", f"{m.get('latency', 0):.2f}s")
                cols[2].metric("Strategy", m.get("strategy_name", ""))

    # ── Chat input ────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask a question about the papers..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching papers and generating answer..."):
                try:
                    # Retrieve relevant chunks
                    chunks = retrieve(query=prompt, top_k=top_k)

                    if not chunks:
                        answer = "I could not find relevant information in the indexed papers."
                        citations = []
                        metrics = {}
                    else:
                        # Build history for the generation call
                        history = build_history(
                            [m for m in st.session_state.messages[:-1]]
                        )

                        # Generate response
                        result = generate_response(
                            query=prompt,
                            chunks=chunks,
                            history=history,
                            strategy=strategy,
                        )
                        answer = result.answer
                        citations = result.citations
                        metrics = {
                            "total_tokens": result.total_tokens,
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.completion_tokens,
                            "latency": result.latency_seconds,
                            "strategy_name": result.strategy_name,
                        }

                        # Store metrics history for dashboard
                        st.session_state.metrics_history.append({
                            "strategy": result.strategy_name,
                            "strategy_num": strategy,
                            "total_tokens": result.total_tokens,
                            "latency": result.latency_seconds,
                            "question": prompt[:60],
                        })

                    st.markdown(answer)

                    if citations:
                        with st.expander(f"References ({len(citations)} sources)"):
                            for citation in citations:
                                st.markdown(f"- {citation}")

                    if metrics:
                        cols = st.columns(3)
                        cols[0].metric("Tokens", metrics.get("total_tokens", 0))
                        cols[1].metric("Latency", f"{metrics.get('latency', 0):.2f}s")
                        cols[2].metric("Strategy", metrics.get("strategy_name", ""))

                except Exception as e:
                    st.error(f"Error generating response: {e}")
                    answer = f"Error: {e}"
                    citations = []
                    metrics = {}

        # Save assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "citations": citations,
            "metrics": metrics,
        })
