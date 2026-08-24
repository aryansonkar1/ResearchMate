"""
Indexing layer: dense embeddings + FAISS, sparse BM25, and a metadata store
that keeps chunk objects addressable by id for both index types.
"""
from __future__ import annotations

import os
import pickle
import re
from typing import Dict, List, Optional

import numpy as np

from config import settings
from src.pdf_processing import Chunk

_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


class EmbeddingModel:
    """Lazy-loaded sentence-transformers wrapper so the app starts instantly
    and only pays the model-download/load cost when the user actually
    processes a paper."""

    _model = None

    @classmethod
    def get(cls):
        if cls._model is None:
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer(settings.embedding_model)
        return cls._model

    @classmethod
    def encode(cls, texts: List[str]) -> np.ndarray:
        """Encode document texts for indexing."""
        model = cls.get()
        vecs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
        return vecs.astype("float32")

    @classmethod
    def encode_query(cls, query: str) -> np.ndarray:
        """Encode a search query — applies BGE instruction prefix when applicable."""
        model = cls.get()
        # BGE models need a task instruction prefix on queries (not on documents)
        is_bge = "bge" in settings.embedding_model.lower()
        text = f"Represent this sentence for searching relevant passages: {query}" if is_bge else query
        vecs = model.encode([text], convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
        return vecs[0].astype("float32")


class FaissIndex:
    """Cosine-similarity search via inner product on L2-normalized vectors."""

    def __init__(self, dim: Optional[int] = None):
        self.dim = dim
        self.index = None
        self.id_map: List[str] = []  # position -> chunk_id

    def build(self, vectors: np.ndarray, ids: List[str]):
        import faiss

        self.dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vectors)
        self.id_map = list(ids)

    def add(self, vectors: np.ndarray, ids: List[str]):
        if self.index is None:
            self.build(vectors, ids)
            return
        self.index.add(vectors)
        self.id_map.extend(ids)

    def search(self, query_vec: np.ndarray, top_k: int) -> List[tuple]:
        if self.index is None or self.index.ntotal == 0:
            return []
        top_k = min(top_k, self.index.ntotal)
        scores, idxs = self.index.search(query_vec.reshape(1, -1), top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((self.id_map[idx], float(score)))
        return results

    def save(self, path: str):
        import faiss

        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, path + ".faiss")
        with open(path + ".ids.pkl", "wb") as f:
            pickle.dump(self.id_map, f)

    def load(self, path: str):
        import faiss

        self.index = faiss.read_index(path + ".faiss")
        with open(path + ".ids.pkl", "rb") as f:
            self.id_map = pickle.load(f)


class BM25Index:
    def __init__(self):
        self.bm25 = None
        self.id_map: List[str] = []
        self.corpus_tokens: List[List[str]] = []

    def build(self, texts: List[str], ids: List[str]):
        from rank_bm25 import BM25Okapi

        self.corpus_tokens = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        self.id_map = list(ids)

    def add(self, texts: List[str], ids: List[str]):
        # rank_bm25 has no incremental API; rebuild with combined corpus.
        new_tokens = [tokenize(t) for t in texts]
        self.corpus_tokens.extend(new_tokens)
        self.id_map.extend(ids)
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int) -> List[tuple]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.id_map[i], float(scores[i])) for i in top_idx if scores[i] > 0]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".bm25.pkl", "wb") as f:
            pickle.dump({"corpus_tokens": self.corpus_tokens, "id_map": self.id_map}, f)

    def load(self, path: str):
        from rank_bm25 import BM25Okapi

        with open(path + ".bm25.pkl", "rb") as f:
            data = pickle.load(f)
        self.corpus_tokens = data["corpus_tokens"]
        self.id_map = data["id_map"]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None


class MetadataStore:
    """Chunk objects addressable by id, plus a registry of ingested papers."""

    def __init__(self):
        self.chunks: Dict[str, Chunk] = {}
        self.papers: Dict[str, dict] = {}  # paper_id -> {title, filename, num_pages}

    def add_chunks(self, chunks: List[Chunk]):
        for c in chunks:
            self.chunks[c.chunk_id] = c

    def add_paper(self, paper_id: str, title: str, filename: str, num_pages: int):
        self.papers[paper_id] = {"title": title, "filename": filename, "num_pages": num_pages}

    def get(self, chunk_id: str) -> Optional[Chunk]:
        return self.chunks.get(chunk_id)

    def get_many(self, chunk_ids: List[str]) -> List[Chunk]:
        return [self.chunks[c] for c in chunk_ids if c in self.chunks]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".meta.pkl", "wb") as f:
            pickle.dump({"chunks": self.chunks, "papers": self.papers}, f)

    def load(self, path: str):
        with open(path + ".meta.pkl", "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.papers = data["papers"]


class IndexManager:
    """Owns the dense index, sparse index, and metadata store for one
    research session, and exposes a simple ingest() API."""

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.faiss_index = FaissIndex()
        self.bm25_index = BM25Index()
        self.metadata = MetadataStore()
        self._base_path = os.path.join(settings.index_dir, session_id)
        
        # Auto-load state if it exists on disk
        if os.path.exists(self._base_path + ".meta.pkl"):
            try:
                self.load()
            except Exception as e:
                print(f"Warning: Failed to load existing index from {self._base_path}: {e}")

    @property
    def is_empty(self) -> bool:
        return len(self.metadata.chunks) == 0

    def ingest_chunks(self, chunks: List[Chunk]):
        if not chunks:
            return
        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        vectors = EmbeddingModel.encode(texts)

        self.faiss_index.add(vectors, ids)
        self.bm25_index.add(texts, ids)
        self.metadata.add_chunks(chunks)

    def ingest_paper(self, paper, chunks: List[Chunk]):
        self.metadata.add_paper(paper.paper_id, paper.title, paper.filename, paper.num_pages)
        self.ingest_chunks(chunks)
        self.save()  # Auto-persist to disk so other processes can read it

    def save(self):
        self.faiss_index.save(self._base_path)
        self.bm25_index.save(self._base_path)
        self.metadata.save(self._base_path)

    def load(self):
        self.faiss_index.load(self._base_path)
        self.bm25_index.load(self._base_path)
        self.metadata.load(self._base_path)
