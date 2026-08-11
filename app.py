"""
ResearchMate — Advanced Research Paper RAG
Streamlit front-end for the pipeline defined in src/pipeline.py.
"""
import os
import time

import streamlit as st

from config import settings
from src.pipeline import ResearchMateRAG

st.set_page_config(page_title="ResearchMate", page_icon="📚", layout="wide")

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
if "rag" not in st.session_state:
    st.session_state.rag = ResearchMateRAG(session_id=st.session_state.get("session_id", "default"))
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of QueryResult
if "api_key_override" not in st.session_state:
    st.session_state.api_key_override = ""

rag: ResearchMateRAG = st.session_state.rag

# --------------------------------------------------------------------------- #
# Sidebar: setup, upload, settings
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("📚 ResearchMate")
    st.caption("Advanced Research Paper RAG")

    st.subheader("🔑 LLM Configuration")
    if settings.groq_api_key:
        # Key already loaded from .env — no need to ask again
        st.success(f"✅ LLM ready · `{settings.llm_model}`")
        st.caption("Key loaded from environment / .env")
    else:
        # No key found — let the user paste one in for this session
        key_input = st.text_input(
            "Groq API key",
            value=st.session_state.api_key_override,
            type="password",
            placeholder="gsk_...",
            help="Get a free key at https://console.groq.com — or set GROQ_API_KEY in your .env file.",
        )
        if key_input:
            st.session_state.api_key_override = key_input
            settings.groq_api_key = key_input
            st.success(f"✅ LLM ready · `{settings.llm_model}`")
        else:
            st.warning("No API key — retrieval still works, but answers won't be synthesized.")

    st.divider()
    st.subheader("📄 Upload Papers")
    uploaded_files = st.file_uploader("Upload research papers (PDF)", type=["pdf"], accept_multiple_files=True)

    if uploaded_files and st.button("Process & Index Papers", type="primary", use_container_width=True):
        progress = st.progress(0.0, text="Starting...")
        status = st.empty()
        n = len(uploaded_files)
        for i, uf in enumerate(uploaded_files):
            save_path = os.path.join(settings.uploads_dir, uf.name)
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())

            def cb(msg, _i=i, _name=uf.name):
                status.info(f"[{_name}] {msg}")

            try:
                info = rag.ingest_pdf(save_path, progress_cb=cb)
                status.success(f"✅ {info['title']} — {info['num_chunks']} chunks from {info['num_pages']} pages.")
            except Exception as e:  # noqa: BLE001
                status.error(f"❌ Failed to process {uf.name}: {e}")
            progress.progress((i + 1) / n, text=f"Processed {i+1}/{n} files")
        time.sleep(0.3)
        progress.empty()

    st.divider()
    st.subheader("📑 Indexed Papers")
    if rag.papers:
        for pid, meta in rag.papers.items():
            st.markdown(f"- **{meta['title']}** ({meta['num_pages']} pages)")
    else:
        st.caption("No papers indexed yet.")

    st.divider()
    with st.expander("⚙️ Retrieval settings"):
        settings.final_evidence_k = st.slider("Final evidence chunks", 2, 12, settings.final_evidence_k)
        settings.rerank_top_k = st.slider("Reranker top-k", 4, 30, settings.rerank_top_k)
        settings.max_retrieval_rounds = st.slider("Max retrieval rounds", 1, 3, settings.max_retrieval_rounds)

# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.header("Ask about your papers")

paper_options = {meta["title"]: pid for pid, meta in rag.papers.items()}
selected_titles = st.multiselect(
    "Restrict to specific papers (leave empty to search all — useful for cross-paper comparison)",
    options=list(paper_options.keys()),
)
paper_filter = [paper_options[t] for t in selected_titles] if selected_titles else None

query = st.chat_input("Ask a question, e.g. 'How do these papers evaluate few-shot performance?'")

if query:
    if rag.index.is_empty:
        st.error("Upload and process at least one PDF first (see sidebar).")
    else:
        with st.spinner("Retrieving evidence, evaluating sufficiency, and generating an answer..."):
            result = rag.ask(query, paper_filter=paper_filter)
        st.session_state.chat_history.append(result)

for result in reversed(st.session_state.chat_history):
    with st.chat_message("user"):
        st.markdown(result.query)
    with st.chat_message("assistant"):
        st.markdown(result.answer)

        badge = "🟢 Evidence sufficient" if not result.used_query_expansion else "🟡 Query expansion was used"
        st.caption(badge + (f" — {result.sufficiency_reasoning}" if result.sufficiency_reasoning else ""))

        if result.contradictions:
            st.warning(f"⚠️ {len(result.contradictions)} contradiction(s) detected between papers")
            for c in result.contradictions:
                st.markdown(f"**{c.paper_a}** vs **{c.paper_b}**: {c.explanation}")
                st.markdown(f"> *{c.paper_a}*: {c.claim_a}")
                st.markdown(f"> *{c.paper_b}*: {c.claim_b}")

        with st.expander(f"📎 Sources ({len(result.citations)})"):
            for i, cite in enumerate(result.citations, 1):
                st.markdown(f"**[{i}]** {cite}")

        with st.expander("🔍 Evidence used"):
            for i, sc in enumerate(result.evidence, 1):
                st.markdown(f"**[{i}] {sc.chunk.citation_label()}** — score `{sc.score:.3f}`")
                st.text(sc.chunk.text[:600] + ("..." if len(sc.chunk.text) > 600 else ""))
                st.markdown("---")

        with st.expander("🧭 Retrieval pipeline trace"):
            for step in result.steps_log:
                st.markdown(f"- {step}")
            if result.expanded_queries:
                st.markdown(f"**Expanded queries used:** {result.expanded_queries}")
