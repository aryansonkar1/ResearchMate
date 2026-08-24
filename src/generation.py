"""
Generation layer: a thin Groq client plus the three LLM-driven stages
of the pipeline — claim extraction, contradiction detection, and final
answer generation with citations.

Default model: llama-3.3-70b-versatile  (free tier on Groq)
Override via GROQ_MODEL env var.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from config import settings
from src.pdf_processing import Chunk


class LLMClient:
    """Wraps the Groq Chat Completions API (OpenAI-compatible).
    Returns None on failure so callers fall back to heuristics instead of
    crashing the whole pipeline."""

    _client = None

    @classmethod
    def _get_client(cls):
        if cls._client is None:
            from groq import Groq  # installed via `pip install groq`

            if not settings.groq_api_key:
                raise RuntimeError("No GROQ_API_KEY configured.")
            cls._client = Groq(api_key=settings.groq_api_key)
        return cls._client

    @classmethod
    def is_configured(cls) -> bool:
        return bool(settings.groq_api_key)

    @classmethod
    def generate(cls, system: str, user: str, max_tokens: Optional[int] = None) -> Optional[str]:
        try:
            client = cls._get_client()
            resp = client.chat.completions.create(
                model=settings.llm_model,
                max_tokens=max_tokens or settings.llm_max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return resp.choices[0].message.content.strip()
        except Exception:  # noqa: BLE001
            return None

    @classmethod
    def generate_stream(cls, system: str, user: str, max_tokens: Optional[int] = None):
        client = cls._get_client()
        resp = client.chat.completions.create(
            model=settings.llm_model,
            max_tokens=max_tokens or settings.llm_max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            stream=True
        )
        for chunk in resp:
            content = chunk.choices[0].delta.content
            if content:
                yield content

    @classmethod
    def generate_json(cls, system: str, user: str, max_tokens: Optional[int] = None) -> Optional[dict]:
        try:
            client = cls._get_client()
            resp = client.chat.completions.create(
                model=settings.llm_model,
                max_tokens=max_tokens or settings.llm_max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system + "\n\nRespond ONLY with valid JSON."},
                    {"role": "user", "content": user},
                ],
            )
            raw = resp.choices[0].message.content.strip()
            return json.loads(raw)
        except Exception as e:
            print(f"Groq API Error in generate_json: {e}")
            return None


def _format_evidence(chunks: List[Chunk]) -> str:
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] Source: {c.citation_label()}\n{c.text}\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------

@dataclass
class Claim:
    paper_id: str
    paper_title: str
    claim_text: str
    source_chunk_id: str


def extract_claims(chunks: List[Chunk], query: str) -> List[Claim]:
    """Ask the LLM to pull out atomic, checkable claims relevant to the query
    from each evidence chunk, tagged with their source paper. Falls back to
    treating each chunk as a single claim if the LLM is unavailable."""
    if not chunks:
        return []

    if not LLMClient.is_configured():
        return [
            Claim(paper_id=c.paper_id, paper_title=c.paper_title, claim_text=c.text[:280], source_chunk_id=c.chunk_id)
            for c in chunks
        ]

    system = (
        "You are a research assistant extracting atomic factual claims from paper excerpts. "
        "A claim is a single, self-contained statement of fact/finding/method relevant to the user's question. "
        "Only extract claims actually supported by the given excerpt."
    )
    user = (
        f"User question: {query}\n\nExcerpts:\n{_format_evidence(chunks)}\n\n"
        'Return JSON: {"claims": [{"source_index": <int, 1-based, matches [n] above>, "claim": "<text>"}]}. '
        "Extract at most 3 claims per excerpt."
    )
    data = LLMClient.generate_json(system, user)
    if not data or "claims" not in data:
        return [
            Claim(paper_id=c.paper_id, paper_title=c.paper_title, claim_text=c.text[:280], source_chunk_id=c.chunk_id)
            for c in chunks
        ]

    claims = []
    for item in data["claims"]:
        idx = item.get("source_index")
        text = item.get("claim", "").strip()
        if not text or not isinstance(idx, int) or not (1 <= idx <= len(chunks)):
            continue
        c = chunks[idx - 1]
        claims.append(Claim(paper_id=c.paper_id, paper_title=c.paper_title, claim_text=text, source_chunk_id=c.chunk_id))
    return claims


# ---------------------------------------------------------------------------
# Contradiction detection
# ---------------------------------------------------------------------------

@dataclass
class Contradiction:
    paper_a: str
    claim_a: str
    paper_b: str
    claim_b: str
    explanation: str


def detect_contradictions(claims: List[Claim]) -> List[Contradiction]:
    """Compares claims that come from *different* papers and flags genuine
    contradictions (not just differences in phrasing or scope)."""
    papers_involved = {c.paper_id for c in claims}
    if len(papers_involved) < 2 or not claims:
        return []
    if not LLMClient.is_configured():
        return []

    numbered = "\n".join(f"[{i+1}] ({c.paper_title}): {c.claim_text}" for i, c in enumerate(claims))
    system = (
        "You are a meticulous scientific reviewer comparing claims extracted from different research papers. "
        "Identify pairs of claims from DIFFERENT papers that genuinely contradict each other "
        "(opposite findings, incompatible numbers, conflicting conclusions) — not merely claims about "
        "different topics or claims that are simply complementary."
    )
    user = (
        f"Claims:\n{numbered}\n\n"
        'Return JSON: {"contradictions": [{"index_a": <int>, "index_b": <int>, "explanation": "<why they conflict>"}]}. '
        "Only include real contradictions. If none, return an empty list."
    )
    data = LLMClient.generate_json(system, user)
    if not data or "contradictions" not in data:
        return []

    out = []
    for item in data["contradictions"]:
        ia, ib = item.get("index_a"), item.get("index_b")
        if not (isinstance(ia, int) and isinstance(ib, int)):
            continue
        if not (1 <= ia <= len(claims)) or not (1 <= ib <= len(claims)):
            continue
        a, b = claims[ia - 1], claims[ib - 1]
        if a.paper_id == b.paper_id:
            continue
        out.append(
            Contradiction(
                paper_a=a.paper_title,
                claim_a=a.claim_text,
                paper_b=b.paper_title,
                claim_b=b.claim_text,
                explanation=item.get("explanation", "").strip(),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Final answer generation
# ---------------------------------------------------------------------------

@dataclass
class GeneratedAnswer:
    answer: str
    citations: List[str]
    used_fallback: bool = False


def generate_answer(query: str, chunks: List[Chunk], contradictions: List[Contradiction]) -> GeneratedAnswer:
    citations = [c.citation_label() for c in chunks]
    if not LLMClient.is_configured():
        preview = "\n\n".join(f"- {c.text[:300]}... [{c.citation_label()}]" for c in chunks[:4])
        return GeneratedAnswer(
            answer=(
                "No GROQ_API_KEY is configured, so I can't generate a synthesized answer. "
                "Here is the most relevant evidence retrieved:\n\n" + preview
            ),
            citations=citations,
            used_fallback=True,
        )

    contradiction_note = ""
    if contradictions:
        contradiction_note = "\n\nKnown contradictions between papers to flag if relevant:\n" + "\n".join(
            f"- {c.paper_a} vs {c.paper_b}: {c.explanation}" for c in contradictions
        )

    system = (
        "You are ResearchMate, an assistant that answers questions about a set of research papers using ONLY "
        "the provided excerpts. Cite sources inline using the bracket numbers [n] matching the excerpts. "
        "If the excerpts don't fully answer the question, say so explicitly. If papers disagree, explain the "
        "disagreement rather than silently picking one side."
    )
    user = f"Question: {query}\n\nExcerpts:\n{_format_evidence(chunks)}{contradiction_note}\n\nWrite a clear, well-cited answer."
    answer = LLMClient.generate(system, user)
    if answer is None:
        preview = "\n\n".join(f"- {c.text[:300]}... [{c.citation_label()}]" for c in chunks[:4])
        return GeneratedAnswer(
            answer="The LLM call failed. Here is the most relevant evidence retrieved:\n\n" + preview,
            citations=citations,
            used_fallback=True,
        )
    return GeneratedAnswer(answer=answer, citations=citations, used_fallback=False)
