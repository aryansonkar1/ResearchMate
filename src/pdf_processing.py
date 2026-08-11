"""
PDF Extraction + Section-aware Chunking
=========================================
Uses PyMuPDF (fitz) because it exposes per-span font-size/flag information,
which lets us heuristically detect section headings (Abstract, Introduction,
Methods, Results, ...) without any ML model. Headings are then used to keep
chunks aligned with the paper's logical structure instead of chunking blindly
by character count.
"""
from __future__ import annotations

import os
import re
import statistics
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

try:
    import pymupdf as fitz  # PyMuPDF's current import name
except ImportError:  # pragma: no cover - older pymupdf releases
    import fitz

from config import settings


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page_start: int
    page_end: int
    text: str
    word_count: int = 0

    def __post_init__(self):
        if not self.word_count:
            self.word_count = len(self.text.split())

    def citation_label(self) -> str:
        pages = f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"
        section = f", {self.section}" if self.section and self.section != "Body" else ""
        return f"{self.paper_title} ({pages}{section})"


@dataclass
class ParsedPaper:
    paper_id: str
    title: str
    filename: str
    num_pages: int
    sections: List[dict] = field(default_factory=list)  # {title, page_start, page_end, text}


_HEADING_PATTERNS = re.compile(
    r"^(abstract|introduction|background|related work|methods?|methodology|materials and methods|"
    r"experiments?|results?|discussion|conclusion[s]?|references|acknowledg(e)?ments?|appendix|"
    r"limitations|future work|evaluation|analysis|dataset[s]?)\b",
    re.IGNORECASE,
)


def _guess_title(doc: "fitz.Document", filename: str) -> str:
    meta_title = (doc.metadata or {}).get("title", "").strip()
    if meta_title and len(meta_title) > 3 and "untitled" not in meta_title.lower():
        return meta_title
    # Fallback: largest font text on page 1
    try:
        page = doc[0]
        spans = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span["text"].strip():
                        spans.append(span)
        if spans:
            max_size = max(s["size"] for s in spans)
            title_spans = [s["text"].strip() for s in spans if s["size"] >= max_size - 0.5]
            title = " ".join(title_spans).strip()
            if title:
                return title[:200]
    except Exception:
        pass
    return os.path.splitext(os.path.basename(filename))[0]


def extract_pdf(path: str) -> ParsedPaper:
    """Extract text from a PDF, detect section headings via font-size heuristics,
    and group text into sections with page ranges."""
    doc = fitz.open(path)
    paper_id = str(uuid.uuid4())[:8]
    title = _guess_title(doc, path)
    num_pages = len(doc)

    all_spans = []  # (page_no, size, bold, text)
    for page_no in range(len(doc)):
        page = doc[page_no]
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                line_text_parts = []
                sizes = []
                bold = False
                for span in line.get("spans", []):
                    t = span["text"]
                    if not t.strip():
                        continue
                    line_text_parts.append(t)
                    sizes.append(span["size"])
                    if span["flags"] & 2**4:  # bold flag
                        bold = True
                if not line_text_parts:
                    continue
                # Join spans with a space so words from adjacent spans don't merge;
                # collapse any runs of whitespace that result.
                line_text = " ".join(p.strip() for p in line_text_parts if p.strip())
                line_text = " ".join(line_text.split())  # collapse double-spaces
                if not line_text:
                    continue
                avg_size = sum(sizes) / len(sizes) if sizes else 0
                all_spans.append((page_no + 1, avg_size, bold, line_text))

    if not all_spans:
        doc.close()
        return ParsedPaper(paper_id=paper_id, title=title, filename=path, num_pages=num_pages, sections=[])

    body_sizes = [s for (_, s, _, _) in all_spans]
    median_size = statistics.median(body_sizes)
    heading_threshold = median_size * settings.heading_font_ratio

    sections: List[dict] = []
    current_title = "Body"
    current_page_start = all_spans[0][0]
    current_text_parts: List[str] = []
    last_page = current_page_start

    def flush_section(end_page: int):
        text = " ".join(current_text_parts).strip()
        if text:
            sections.append(
                {
                    "title": current_title,
                    "page_start": current_page_start,
                    "page_end": end_page,
                    "text": text,
                }
            )

    for page_no, size, bold, line_text in all_spans:
        word_count = len(line_text.split())
        looks_like_heading = (
            word_count <= settings.heading_max_words
            and (size >= heading_threshold or bold)
            and not line_text.endswith(".")
        )
        matches_known_heading = bool(_HEADING_PATTERNS.match(line_text.strip()))

        if looks_like_heading or matches_known_heading:
            # close out previous section
            flush_section(last_page)
            current_title = line_text.strip().title()[:80]
            current_page_start = page_no
            current_text_parts = []
        else:
            current_text_parts.append(line_text)
        last_page = page_no

    flush_section(last_page)
    doc.close()

    # Merge tiny/empty sections (e.g. stray headings with no body) into neighbours
    merged: List[dict] = []
    for sec in sections:
        if merged and len(sec["text"].split()) < 15:
            merged[-1]["text"] += " " + sec["text"]
            merged[-1]["page_end"] = sec["page_end"]
        else:
            merged.append(sec)

    return ParsedPaper(
        paper_id=paper_id,
        title=title,
        filename=os.path.basename(path),
        num_pages=num_pages,
        sections=merged,
    )


def chunk_paper(paper: ParsedPaper) -> List[Chunk]:
    """Section-aware sliding-window chunking. Each section's text is split into
    overlapping windows of ~chunk_size_words, preserving section title + page
    range metadata on every chunk."""
    chunks: List[Chunk] = []
    size = settings.chunk_size_words
    overlap = settings.chunk_overlap_words

    for sec in paper.sections:
        words = sec["text"].split()
        if not words:
            continue
        if len(words) <= size:
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4())[:12],
                    paper_id=paper.paper_id,
                    paper_title=paper.title,
                    section=sec["title"],
                    page_start=sec["page_start"],
                    page_end=sec["page_end"],
                    text=sec["text"],
                )
            )
            continue

        step = max(size - overlap, 1)
        for start in range(0, len(words), step):
            window = words[start : start + size]
            if not window:
                continue
            # crude page estimate: proportional position within the section's page range
            span = max(sec["page_end"] - sec["page_start"], 0)
            frac_start = start / len(words)
            frac_end = min((start + size) / len(words), 1.0)
            page_start = sec["page_start"] + round(span * frac_start)
            page_end = sec["page_start"] + round(span * frac_end)
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4())[:12],
                    paper_id=paper.paper_id,
                    paper_title=paper.title,
                    section=sec["title"],
                    page_start=page_start,
                    page_end=max(page_end, page_start),
                    text=" ".join(window),
                )
            )
            if start + size >= len(words):
                break

    return chunks


def process_pdf(path: str) -> tuple[ParsedPaper, List[Chunk]]:
    paper = extract_pdf(path)
    chunks = chunk_paper(paper)
    return paper, chunks
