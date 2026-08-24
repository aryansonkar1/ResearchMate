import streamlit as st
import os
import time

from src.pipeline import ResearchMateRAG
from src.retrieval import hybrid_search, Reranker, dedupe_and_select
from src.generation import LLMClient, _format_evidence
from config import settings

st.set_page_config(page_title="ResearchMate RAG", page_icon="🤖", layout="wide")

# Hide Streamlit Default Menu (except header)
hide_st_style = """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            </style>
            """
st.markdown(hide_st_style, unsafe_allow_html=True)

st.title("🤖 ResearchMate RAG")
st.subheader("Streamlit Interface")

@st.cache_resource
def get_rag():
    return ResearchMateRAG(session_id="api_default")

rag = get_rag()

# ---------------- Sidebar for PDF uploads ----------------
st.sidebar.title("📚 Upload Resources")
uploaded_files = st.sidebar.file_uploader("Select PDFs", accept_multiple_files=True, type=['pdf'])
if st.sidebar.button("Index Papers", use_container_width=True):
    if uploaded_files:
        temp_dir = "data/uploads"
        os.makedirs(temp_dir, exist_ok=True)
        with st.spinner("Indexing..."):
            for f in uploaded_files:
                temp_path = os.path.join(temp_dir, f.name)
                with open(temp_path, "wb") as w:
                    w.write(f.getvalue())
                rag.ingest_pdf(temp_path)
        st.sidebar.success(f"Indexed {len(uploaded_files)} papers successfully!")
    else:
        st.sidebar.warning("Please upload files first.")

st.sidebar.markdown("---")
fast_mode = st.sidebar.checkbox("⚡ Fast Mode (Low Latency)", value=True, help="Disables deep contradictory analysis and claim extraction for instant answers.")

# ---------------- Main Chat ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "evidence" in msg:
            with st.expander("Sources Cited"):
                for e in msg["evidence"]:
                    st.markdown(f"**[{e.chunk.paper_title}]**\n\n{e.chunk.text}")

query = st.chat_input("E.g., How do these papers evaluate performance?")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
        
    with st.chat_message("assistant"):
        status = st.empty()
        status.info("🔍 Retrieving and Reranking evidence...")
        
        if fast_mode:
            # Bypass heavy rigorous LLM logic (Fast TTFT)
            raw_hits = hybrid_search(rag.index, query)
            reranked = Reranker.rerank(query, dedupe_and_select(raw_hits, settings.rerank_top_k * 2))
            good_evidence = [e for e in reranked if e.score >= settings.min_evidence_score][:settings.final_evidence_k]
            if not good_evidence and reranked:
                good_evidence = [reranked[0]]
            final_evidence = dedupe_and_select(good_evidence, settings.final_evidence_k)
        else:
            # Run standard RAG pipeline (Retrieval + Sufficiency + Dedupe + Claims + Contradictions)
            result = rag.ask(query)
            final_evidence = result.evidence
        
        if not final_evidence:
            st.error("No relevant evidence strictly found in the database. I cannot answer this without hallucinating.")
            st.session_state.messages.append({"role": "assistant", "content": "No relevant evidence found.", "evidence": []})
        else:
            status.info("✍️ Generating streaming response...")
            
            # Format evidence for the LLM
            chunks = [e.chunk for e in final_evidence]
            evidence_text = _format_evidence(chunks)
            
            system = (
                "You are ResearchMate, an assistant that answers questions about a set of research papers using ONLY "
                "the provided excerpts. Cite sources inline using the bracket numbers [n] matching the excerpts. "
                "Do NOT hallucinate. If the user asks something outside the scope of the excerpts, simply state that."
            )
            user = f"Question: {query}\n\nExcerpts:\n{evidence_text}\n\nWrite a clear, well-cited answer."
            
            # STREAM THE RESPONSE WITH METRICS!
            start_gen_time = time.time()
            metrics = {"ttft": 0.0}
            
            def metric_stream_wrapper(stream):
                first = True
                for c in stream:
                    if first:
                        metrics["ttft"] = time.time() - start_gen_time
                        first = False
                    yield c

            response_stream = LLMClient.generate_stream(system, user)
            final_response = st.write_stream(metric_stream_wrapper(response_stream))
            
            total_gen_time = time.time() - start_gen_time
            status.empty()
            
            # Display Telemetry Dashboard
            input_tokens = (len(system) + len(user)) // 4
            output_tokens = len(final_response) // 4
            
            metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
            metrics_col1.metric("⏱️ TTFT (First Token)", f"{metrics['ttft']:.2f}s")
            metrics_col2.metric("⚡ Total Gen Time", f"{total_gen_time:.2f}s")
            metrics_col3.metric("📊 Token Usage (Est)", f"{input_tokens} In | {output_tokens} Out")
            
            with st.expander("Sources Cited"):
                for e in final_evidence:
                    st.markdown(f"**[{e.chunk.paper_title}]**\n> {e.chunk.text}")
                    
            st.session_state.messages.append({
                "role": "assistant", 
                "content": final_response,
                "evidence": final_evidence
            })
