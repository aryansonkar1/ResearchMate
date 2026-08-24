"""
Retrieval layer: hybrid (dense + sparse) search fused with Reciprocal Rank
Fusion, cross-encoder reranking, LLM-based evidence sufficiency evaluation,
and query expansion for a second retrieval round when evidence is weak.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from config import settings
from src.generation import LLMClient
from src.indexing import EmbeddingModel, IndexManager
from src.pdf_processing import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None


def hybrid_search(index: IndexManager, query: str, paper_filter: Optional[List[str]] = None) -> List[ScoredChunk]:
    """Dense (FAISS via BGE) + sparse (BM25 raw query) retrieval combined via Reciprocal Rank
    Fusion: score(d) = sum(1 / (k + rank_i(d))) over each retriever that
    surfaced d. This is robust to the very different score scales of cosine
    similarity vs BM25."""
    
    query_vec = EmbeddingModel.encode_query(query)
    dense_hits = index.faiss_index.search(query_vec, settings.dense_top_k)
    sparse_hits = index.bm25_index.search(query, settings.sparse_top_k)

    rrf_scores: dict = {}
    dense_rank_map, sparse_rank_map = {}, {}
    for rank, (cid, _score) in enumerate(dense_hits):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (settings.rrf_k + rank + 1)
        dense_rank_map[cid] = rank + 1
    for rank, (cid, _score) in enumerate(sparse_hits):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (settings.rrf_k + rank + 1)
        sparse_rank_map[cid] = rank + 1

    results = []
    for cid, score in rrf_scores.items():
        chunk = index.metadata.get(cid)
        if chunk is None:
            continue
        if paper_filter and chunk.paper_id not in paper_filter:
            continue
        results.append(ScoredChunk(chunk=chunk, score=score, dense_rank=dense_rank_map.get(cid), sparse_rank=sparse_rank_map.get(cid)))

    results.sort(key=lambda r: r.score, reverse=True)
    return results


class Reranker:
    """Lazy-loaded cross-encoder that jointly scores (query, chunk) pairs —
    far more accurate than embedding similarity alone since it attends to
    both texts together."""

    _model = None

    @classmethod
    def get(cls):
        if cls._model is None:
            from sentence_transformers import CrossEncoder

            cls._model = CrossEncoder(settings.cross_encoder_model)
        return cls._model

    @classmethod
    def rerank(cls, query: str, candidates: List[ScoredChunk], top_k: Optional[int] = None) -> List[ScoredChunk]:
        if not candidates:
            return []
        top_k = top_k or settings.rerank_top_k
        model = cls.get()
        pairs = [[query, c.chunk.text] for c in candidates]
        scores = model.predict(pairs)
        for c, s in zip(candidates, scores):
            c.score = float(s)
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k]


@dataclass
class SufficiencyResult:
    sufficient: bool
    reasoning: str
    missing_aspects: List[str]


def evaluate_sufficiency(query: str, chunks: List[ScoredChunk]) -> SufficiencyResult:
    """Decides whether the retrieved+reranked evidence is enough to answer
    the query. Prefers an LLM judgment; falls back to a score-floor heuristic
    when no API key is configured."""
    if not chunks:
        return SufficiencyResult(False, "No evidence retrieved.", ["everything"])

    if not LLMClient.is_configured():
        top_score = chunks[0].score
        sufficient = top_score >= settings.sufficiency_score_floor
        reasoning = f"Heuristic check (no LLM configured): top rerank score {top_score:.3f}."
        return SufficiencyResult(sufficient, reasoning, [] if sufficient else ["higher-confidence matches"])

    excerpt_block = "\n".join(f"[{i+1}] {c.chunk.citation_label()}: {c.chunk.text[:400]}" for i, c in enumerate(chunks))
    system = (
        "You judge whether a set of retrieved excerpts is sufficient to fully and accurately answer a user's "
        "research question. Be strict: partial or tangential coverage counts as insufficient."
    )
    user = (
        f"Question: {query}\n\nRetrieved excerpts:\n{excerpt_block}\n\n"
        'Return JSON: {"sufficient": <true|false>, "reasoning": "<1-2 sentences>", '
        '"missing_aspects": ["<short phrase>", ...]}'
    )
    data = LLMClient.generate_json(system, user)
    if not data:
        top_score = chunks[0].score
        sufficient = top_score >= settings.sufficiency_score_floor
        return SufficiencyResult(sufficient, "LLM judgment unavailable; used heuristic fallback.", [])

    return SufficiencyResult(
        sufficient=bool(data.get("sufficient", False)),
        reasoning=data.get("reasoning", ""),
        missing_aspects=data.get("missing_aspects", []) or [],
    )


def expand_query(query: str, missing_aspects: List[str]) -> List[str]:
    """Generates alternative/expanded queries targeting the aspects the first
    retrieval round missed. Falls back to naive keyword-appending expansion
    when no LLM is configured."""
    if not LLMClient.is_configured():
        if not missing_aspects:
            return [query]
        return [f"{query} {aspect}" for aspect in missing_aspects[: settings.max_query_expansions]]

    system = (
        "You generate alternative search queries to fill gaps in retrieved evidence for a research-paper QA system."
    )
    user = (
        f"Original question: {query}\n"
        f"Aspects not yet covered by retrieved evidence: {', '.join(missing_aspects) if missing_aspects else 'general coverage was weak'}\n\n"
        f'Return JSON: {{"queries": ["<query1>", "<query2>", ...]}} with at most {settings.max_query_expansions} '
        "focused, keyword-rich search queries (not full sentences)."
    )
    data = LLMClient.generate_json(system, user)
    if not data or "queries" not in data or not data["queries"]:
        return [f"{query} {a}" for a in (missing_aspects or [""])][: settings.max_query_expansions] or [query]
    return data["queries"][: settings.max_query_expansions]


def dedupe_and_select(chunks: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
    seen = set()
    out = []
    for c in sorted(chunks, key=lambda x: x.score, reverse=True):
        if c.chunk.chunk_id in seen:
            continue
        seen.add(c.chunk.chunk_id)
        out.append(c)
        if len(out) >= top_k:
            break
    return out
