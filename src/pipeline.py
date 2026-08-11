"""
ResearchMateRAG: orchestrates the full pipeline described in the
architecture diagram —

  PDFs -> extraction -> section-aware chunking -> metadata
       -> embeddings + BM25 -> FAISS + sparse index
       -> hybrid retrieval -> reranker -> evidence evaluation
       -> [insufficient? -> query expansion -> re-retrieval] -> evidence selection
       -> claim extraction -> contradiction detection
       -> LLM generation -> answer + citations
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

from config import settings
from src.generation import Claim, Contradiction, GeneratedAnswer, detect_contradictions, extract_claims, generate_answer
from src.indexing import IndexManager
from src.pdf_processing import Chunk, process_pdf
from src.retrieval import ScoredChunk, dedupe_and_select, evaluate_sufficiency, expand_query, hybrid_search
from src.retrieval import Reranker


@dataclass
class QueryResult:
    query: str
    answer: str
    citations: List[str]
    evidence: List[ScoredChunk]
    contradictions: List[Contradiction]
    sufficiency_reasoning: str
    used_query_expansion: bool
    expanded_queries: List[str]
    steps_log: List[str] = field(default_factory=list)


class ResearchMateRAG:
    def __init__(self, session_id: str = "default"):
        self.index = IndexManager(session_id=session_id)

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def ingest_pdf(self, path: str, progress_cb=None) -> dict:
        """Runs PDF extraction -> section-aware chunking -> metadata ->
        embeddings -> FAISS + BM25 indexing for a single file."""
        if progress_cb:
            progress_cb("Extracting text & detecting sections...")
        paper, chunks = process_pdf(path)

        if progress_cb:
            progress_cb(f"Chunked into {len(chunks)} section-aware passages. Embedding...")
        self.index.ingest_paper(paper, chunks)

        if progress_cb:
            progress_cb("Indexed into FAISS + BM25.")
        return {"paper_id": paper.paper_id, "title": paper.title, "num_pages": paper.num_pages, "num_chunks": len(chunks)}

    @property
    def papers(self) -> dict:
        return self.index.metadata.papers

    # ------------------------------------------------------------------ #
    # Query
    # ------------------------------------------------------------------ #
    def ask(self, query: str, paper_filter: Optional[List[str]] = None) -> QueryResult:
        log: List[str] = []

        if self.index.is_empty:
            return QueryResult(
                query=query,
                answer="No papers have been indexed yet. Upload and process at least one PDF first.",
                citations=[],
                evidence=[],
                contradictions=[],
                sufficiency_reasoning="",
                used_query_expansion=False,
                expanded_queries=[],
                steps_log=["No index available."],
            )

        # 1. Hybrid retrieval (dense + sparse, RRF fused)
        log.append(f"Hybrid retrieval: dense top-{settings.dense_top_k} + sparse top-{settings.sparse_top_k}, fused via RRF.")
        candidates = hybrid_search(self.index, query, paper_filter=paper_filter)
        log.append(f"Fused candidate pool: {len(candidates)} chunks.")

        # 2. Rerank
        reranked = Reranker.rerank(query, candidates)
        log.append(f"Cross-encoder reranked to top-{len(reranked)} candidates.")

        # 3. Evidence evaluation
        sufficiency = evaluate_sufficiency(query, reranked)
        log.append(f"Evidence sufficiency: {'SUFFICIENT' if sufficiency.sufficient else 'INSUFFICIENT'} — {sufficiency.reasoning}")

        expanded_queries: List[str] = []
        used_expansion = False
        all_evidence = list(reranked)

        round_n = 1
        while not sufficiency.sufficient and round_n < settings.max_retrieval_rounds:
            used_expansion = True
            queries = expand_query(query, sufficiency.missing_aspects)
            expanded_queries.extend(queries)
            log.append(f"Round {round_n}: query expansion produced {len(queries)} alternative queries: {queries}")

            round_candidates: List[ScoredChunk] = []
            for q in queries:
                round_candidates.extend(hybrid_search(self.index, q, paper_filter=paper_filter))
            round_reranked = Reranker.rerank(query, dedupe_and_select(round_candidates, settings.rerank_top_k * 2))
            log.append(f"Re-retrieval + rerank surfaced {len(round_reranked)} additional candidates.")

            all_evidence = dedupe_and_select(all_evidence + round_reranked, settings.rerank_top_k)
            sufficiency = evaluate_sufficiency(query, all_evidence)
            log.append(f"Re-evaluated sufficiency: {'SUFFICIENT' if sufficiency.sufficient else 'still INSUFFICIENT'} — {sufficiency.reasoning}")
            round_n += 1

        # 4. Evidence selection
        final_evidence = dedupe_and_select(all_evidence, settings.final_evidence_k)
        log.append(f"Selected final evidence set: {len(final_evidence)} chunks from "
                    f"{len({e.chunk.paper_id for e in final_evidence})} paper(s).")
        final_chunks = [e.chunk for e in final_evidence]

        # 5. Claim extraction
        claims: List[Claim] = extract_claims(final_chunks, query)
        log.append(f"Extracted {len(claims)} atomic claims.")

        # 6. Contradiction detection (only meaningful across >=2 papers)
        contradictions = detect_contradictions(claims)
        log.append(f"Contradiction check: {len(contradictions)} contradiction(s) found.")

        # 7. Answer generation with citations
        result: GeneratedAnswer = generate_answer(query, final_chunks, contradictions)
        log.append("Generated final answer with inline citations." if not result.used_fallback else "LLM unavailable — returned raw evidence fallback.")

        return QueryResult(
            query=query,
            answer=result.answer,
            citations=result.citations,
            evidence=final_evidence,
            contradictions=contradictions,
            sufficiency_reasoning=sufficiency.reasoning,
            used_query_expansion=used_expansion,
            expanded_queries=expanded_queries,
            steps_log=log,
        )
