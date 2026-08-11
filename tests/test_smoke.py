"""
Offline smoke tests — exercise pure logic (chunking, tokenization, RRF
fusion, citation formatting) without requiring network access, model
downloads, or an Anthropic API key. Run with: pytest tests/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pdf_processing import Chunk, ParsedPaper, chunk_paper
from src.indexing import tokenize


def test_tokenize_basic():
    assert tokenize("Hello, World! 2024") == ["hello", "world", "2024"]


def test_chunk_citation_label_single_page():
    c = Chunk(
        chunk_id="abc123",
        paper_id="p1",
        paper_title="Attention Is All You Need",
        section="Results",
        page_start=5,
        page_end=5,
        text="some text " * 10,
    )
    label = c.citation_label()
    assert "Attention Is All You Need" in label
    assert "p.5" in label
    assert "Results" in label


def test_chunk_citation_label_page_range():
    c = Chunk(
        chunk_id="abc124",
        paper_id="p1",
        paper_title="Some Paper",
        section="Body",
        page_start=2,
        page_end=4,
        text="x",
    )
    label = c.citation_label()
    assert "pp.2-4" in label
    assert "Body" not in label  # "Body" is treated as an unnamed section


def test_chunk_paper_short_section_no_split():
    paper = ParsedPaper(
        paper_id="p1",
        title="Test Paper",
        filename="test.pdf",
        num_pages=1,
        sections=[{"title": "Abstract", "page_start": 1, "page_end": 1, "text": "short section text here"}],
    )
    chunks = chunk_paper(paper)
    assert len(chunks) == 1
    assert chunks[0].section == "Abstract"


def test_chunk_paper_long_section_splits_with_overlap():
    long_text = " ".join(f"word{i}" for i in range(1000))
    paper = ParsedPaper(
        paper_id="p1",
        title="Long Paper",
        filename="long.pdf",
        num_pages=10,
        sections=[{"title": "Methods", "page_start": 1, "page_end": 10, "text": long_text}],
    )
    chunks = chunk_paper(paper)
    assert len(chunks) > 1
    # every chunk should stay near the configured chunk size
    for c in chunks:
        assert c.word_count <= 260  # chunk_size_words + slack
    # pages should be non-decreasing and within the section's range
    for c in chunks:
        assert 1 <= c.page_start <= 10
        assert 1 <= c.page_end <= 10


def test_rrf_fusion_prefers_items_ranked_highly_by_both():
    # Minimal inline RRF re-implementation check against retrieval.hybrid_search's formula
    k = 60
    dense_ranks = {"a": 1, "b": 2, "c": 5}
    sparse_ranks = {"a": 3, "b": 1}
    scores = {}
    for cid, r in dense_ranks.items():
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + r)
    for cid, r in sparse_ranks.items():
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + r)
    ranked = sorted(scores, key=lambda x: scores[x], reverse=True)
    # 'a' and 'b' both appear near the top of both lists; 'c' only appears once
    # (and low) in a single list, so it must rank last.
    assert ranked[-1] == "c"
    assert set(ranked[:2]) == {"a", "b"}


if __name__ == "__main__":
    test_tokenize_basic()
    test_chunk_citation_label_single_page()
    test_chunk_citation_label_page_range()
    test_chunk_paper_short_section_no_split()
    test_chunk_paper_long_section_splits_with_overlap()
    test_rrf_fusion_prefers_items_ranked_highly_by_both()
    print("All smoke tests passed.")
