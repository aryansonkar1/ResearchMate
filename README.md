# ResearchMate — Advanced Research Paper RAG

Upload multiple research papers, ask questions across them, and get
cited, contradiction-aware answers. Built as a hybrid (dense + sparse)
retrieval-augmented generation pipeline with a self-correcting retrieval
loop and cross-paper contradiction detection.

## Features

- Upload multiple PDFs and index them in one batch
- Section-aware chunking (Abstract / Methods / Results / ... detected via
  font-size heuristics, not blind character splitting)
- Hybrid retrieval: FAISS dense search + BM25 sparse search, fused with
  Reciprocal Rank Fusion
- Cross-encoder reranking for precision
- LLM-judged evidence sufficiency — if the first retrieval round isn't
  enough, the system automatically expands the query and retrieves again
- Claim extraction per source paper
- Contradiction detection between papers
- Final answer generation with inline citations back to paper/section/page
- Full retrieval trace shown in the UI for transparency

## Architecture

```
Research Papers
      |
      v
 PDF Parsing (PyMuPDF, font-size heading detection)
      |
      v
 Structure + Metadata (sections, pages, paper title)
      |
      v
 Section-aware Chunking (sliding window, overlap)
      |
      v
 Embeddings (sentence-transformers)
      |
   +--+--+
   |     |
 FAISS  BM25
 Dense  Keyword
   |     |
   +--+--+
      |
      v
 Hybrid Search (Reciprocal Rank Fusion)
      |
      v
 Cross-Encoder Reranker
      |
      v
 Evidence Sufficiency Evaluation (LLM judge)
      |
  +---+---+
  |       |
Sufficient  Insufficient
  |       |
  |    Query Expansion -> Re-retrieval -> Reranker -> merge evidence
  |       |
  +---+---+
      |
      v
 Evidence Selection (dedupe, top-k)
      |
      v
 Claim Extraction (per paper)
      |
      v
 Contradiction Detection (cross-paper)
      |
      v
 LLM Answer Generation (with citations)
      |
      v
 Answer + Citations + Contradictions -> Streamlit UI
```

## Project layout

```
researchmate/
├── app.py                  # Streamlit UI
├── config.py                # Settings (env-driven)
├── requirements.txt
├── .env.example
├── src/
│   ├── pdf_processing.py    # PDF extraction + section-aware chunking
│   ├── indexing.py          # Embeddings, FAISS, BM25, metadata store
│   ├── retrieval.py         # Hybrid search, reranker, sufficiency, query expansion
│   ├── generation.py        # LLM client, claim extraction, contradictions, answers
│   └── pipeline.py          # Orchestrates the full pipeline end to end
└── tests/
    └── test_smoke.py        # Non-network unit tests (chunking, RRF, tokenize)
```

## Setup

1. **Create a virtual environment and install dependencies** (requires
   internet access to PyPI and to HuggingFace, since `sentence-transformers`
   downloads the embedding/reranker models on first use):

   ```bash
   python -m venv .venv
   source .venv/bin/activate       # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure your Anthropic API key**:

   ```bash
   cp .env.example .env
   # edit .env and set ANTHROPIC_API_KEY=sk-ant-...
   ```

   Without an API key the app still works end-to-end for retrieval/ranking,
   but falls back to heuristics for evidence-sufficiency judging and returns
   raw evidence snippets instead of a synthesized, cited answer.

3. **Run the app**:

   ```bash
   streamlit run app.py
   ```

4. Open the local URL Streamlit prints (usually http://localhost:8501),
   upload one or more PDF research papers in the sidebar, click
   **Process & Index Papers**, then ask questions in the chat box.

## Comparing papers / detecting contradictions

- Ask a question that naturally spans multiple papers (e.g. *"How do these
  papers' reported accuracy numbers compare?"*) with no paper filter
  selected — the pipeline will retrieve evidence across all indexed papers.
- If claims from different papers conflict, they'll show up in the
  **⚠️ Contradictions detected** panel with an explanation, alongside the
  normal cited answer.
- Use the "Restrict to specific papers" multiselect to scope a question to
  a subset of papers, or leave it empty to search everything.

## Notes on models

- `sentence-transformers/all-MiniLM-L6-v2` (embeddings) and
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker) are downloaded
  automatically from HuggingFace the first time you process a PDF or ask a
  question. Both are small, fast, CPU-friendly models — swap them via
  `EMBEDDING_MODEL` / `CROSS_ENCODER_MODEL` in `.env` for higher quality if
  you have a GPU.
- The Anthropic model defaults to `claude-sonnet-5`; override with
  `ANTHROPIC_MODEL` in `.env`.

## Tests

Non-network unit tests (chunking logic, tokenization, RRF fusion math) can
be run with:

```bash
pytest tests/
```

(Full end-to-end tests require model downloads and an API key, so they're
intentionally excluded from the offline smoke suite.)
