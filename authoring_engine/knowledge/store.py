"""Hybrid keyword + vector + graph knowledge store.

This module ships an in-memory implementation that persists to a single JSON
file. No third-party dependencies. The vector store uses a hashed-feature
TF-IDF projection so semantic retrieval works offline without any model
weights. Swap `KnowledgeStore.embed` to plug in a real embedding model.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z']{1,}")
_STOP = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on",
    "at", "for", "by", "with", "from", "as", "is", "are", "was", "were", "be",
    "been", "being", "this", "that", "these", "those", "it", "its", "into",
    "out", "about", "over", "under", "than", "so", "we", "you", "he", "she",
    "they", "i", "my", "your", "his", "her", "their", "our", "me", "him",
    "them", "us", "not", "no", "yes", "do", "did", "does", "doing", "have",
    "has", "had", "having", "will", "would", "shall", "should", "may", "might",
    "can", "could", "must", "ought", "up", "down", "off", "again", "very",
    "just", "only", "still", "also", "even", "ever",
}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP]


def _hash_vector(tokens: Iterable[str], dim: int = 256) -> dict[int, float]:
    """Deterministic hashed-TF vector in fixed dim."""
    counts: Counter[int] = Counter()
    for tok in tokens:
        h = int(hashlib.blake2s(tok.encode(), digest_size=8).hexdigest(), 16) % dim
        counts[h] += 1
    norm = math.sqrt(sum(c * c for c in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def _cos(a: dict[int, float], b: dict[int, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


@dataclass
class Chunk:
    id: str
    document_id: str
    text: str
    position: int
    vector: dict[int, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class Document:
    id: str
    title: str
    source: str
    text: str
    created_at: float = field(default_factory=lambda: time.time())
    confidence: float = 1.0
    license: str = ""
    language: str = "en"
    provenance: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)


class KnowledgeStore:
    """In-memory store with hybrid retrieval."""

    def __init__(self, chunk_size_words: int = 400, chunk_overlap_pct: float = 0.2):
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_pct = chunk_overlap_pct
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.inverted: dict[str, set[str]] = defaultdict(set)  # token -> chunk_ids
        self.df: Counter[str] = Counter()  # token doc-frequency for BM25-ish scoring

    # ---- ingest ---------------------------------------------------------
    def add_document(self, doc: Document) -> None:
        if doc.id in self.documents:
            return
        self.documents[doc.id] = doc
        for chunk_text, pos in self._split(doc.text):
            cid = f"{doc.id}#{pos}"
            tokens = _tokenize(chunk_text)
            vec = _hash_vector(tokens)
            chunk = Chunk(
                id=cid,
                document_id=doc.id,
                text=chunk_text,
                position=pos,
                vector=vec,
            )
            self.chunks[cid] = chunk
            doc.chunk_ids.append(cid)
            uniq = set(tokens)
            for tok in uniq:
                self.inverted[tok].add(cid)
                self.df[tok] += 1

    def _split(self, text: str) -> Iterable[tuple[str, int]]:
        words = text.split()
        n = len(words)
        if n == 0:
            return
        size = max(1, self.chunk_size_words)
        overlap = int(size * self.chunk_overlap_pct)
        step = max(1, size - overlap)
        pos = 0
        i = 0
        while i < n:
            chunk = " ".join(words[i:i + size])
            yield chunk, pos
            pos += 1
            i += step

    # ---- retrieve -------------------------------------------------------
    def retrieve(
        self,
        query: str,
        *,
        k: int = 8,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
    ) -> list[tuple[Chunk, float]]:
        qtokens = _tokenize(query)
        if not qtokens:
            return []
        qvec = _hash_vector(qtokens)

        candidates: set[str] = set()
        for tok in set(qtokens):
            candidates.update(self.inverted.get(tok, ()))
        if not candidates:
            candidates = set(self.chunks.keys())

        bm25_scores = self._bm25(qtokens, candidates)
        vec_scores = {cid: _cos(qvec, self.chunks[cid].vector) for cid in candidates}

        bm25_max = max(bm25_scores.values(), default=1.0) or 1.0
        vec_max = max(vec_scores.values(), default=1.0) or 1.0

        combined: list[tuple[Chunk, float]] = []
        for cid in candidates:
            s = (
                bm25_weight * (bm25_scores.get(cid, 0.0) / bm25_max)
                + vector_weight * (vec_scores.get(cid, 0.0) / vec_max)
            )
            combined.append((self.chunks[cid], s))
        combined.sort(key=lambda x: -x[1])
        return combined[:k]

    def _bm25(
        self,
        qtokens: list[str],
        candidates: set[str],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> dict[str, float]:
        avg_len = (
            sum(len(_tokenize(self.chunks[cid].text)) for cid in self.chunks) /
            max(1, len(self.chunks))
        )
        N = max(1, len(self.chunks))
        out: dict[str, float] = {}
        qcounter = Counter(qtokens)
        for cid in candidates:
            chunk = self.chunks[cid]
            tokens = _tokenize(chunk.text)
            doc_len = len(tokens) or 1
            tf = Counter(tokens)
            score = 0.0
            for term, qfreq in qcounter.items():
                if term not in tf:
                    continue
                df = max(1, self.df.get(term, 1))
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                term_tf = tf[term]
                norm_tf = (term_tf * (k1 + 1)) / (
                    term_tf + k1 * (1 - b + b * doc_len / max(1.0, avg_len))
                )
                score += idf * norm_tf * qfreq
            out[cid] = score
        return out

    # ---- persistence ----------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {
            "chunk_size_words": self.chunk_size_words,
            "chunk_overlap_pct": self.chunk_overlap_pct,
            "documents": {k: asdict(v) for k, v in self.documents.items()},
            "chunks": {
                k: {
                    "id": v.id,
                    "document_id": v.document_id,
                    "text": v.text,
                    "position": v.position,
                    "vector": v.vector,
                    "tags": v.tags,
                }
                for k, v in self.chunks.items()
            },
            "df": dict(self.df),
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(
            chunk_size_words=data.get("chunk_size_words", 400),
            chunk_overlap_pct=data.get("chunk_overlap_pct", 0.2),
        )
        for did, d in data.get("documents", {}).items():
            doc = Document(**{k: v for k, v in d.items() if k in Document.__annotations__})
            doc.chunk_ids = d.get("chunk_ids", [])
            store.documents[did] = doc
        for cid, c in data.get("chunks", {}).items():
            store.chunks[cid] = Chunk(
                id=c["id"],
                document_id=c["document_id"],
                text=c["text"],
                position=c["position"],
                vector={int(k): float(v) for k, v in (c.get("vector") or {}).items()},
                tags=list(c.get("tags") or ()),
            )
            for tok in set(_tokenize(c["text"])):
                store.inverted[tok].add(cid)
        store.df = Counter(data.get("df", {}))
        return store

    # ---- stats ----------------------------------------------------------
    def stats(self) -> dict:
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "tokens_indexed": sum(len(v) for v in self.inverted.values()),
            "vocabulary_size": len(self.inverted),
        }
