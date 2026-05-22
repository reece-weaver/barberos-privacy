"""Organization layer: clustering, salience ranking, taxonomy tagging.

Cheap, dependency-free clustering. Documents are represented by their
hashed-feature vectors and clustered with simple greedy linkage so we don't
need numpy or sklearn. Good enough for project-sized corpora.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable

from .analyze import analyze_text
from .store import Chunk, Document, KnowledgeStore, _hash_vector, _tokenize


def _cos(a: dict[int, float], b: dict[int, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _doc_vector(doc: Document) -> dict[int, float]:
    return _hash_vector(_tokenize(doc.text))


def cluster_documents(
    store: KnowledgeStore,
    *,
    threshold: float = 0.20,
    max_clusters: int = 24,
) -> list[list[Document]]:
    """Greedy single-pass clustering by cosine similarity of doc vectors."""
    clusters: list[tuple[dict[int, float], list[Document]]] = []
    docs = list(store.documents.values())
    docs.sort(key=lambda d: -len(d.text))

    for doc in docs:
        vec = _doc_vector(doc)
        best_idx, best_sim = -1, 0.0
        for i, (centroid, _members) in enumerate(clusters):
            sim = _cos(vec, centroid)
            if sim > best_sim:
                best_sim, best_idx = sim, i
        if best_sim >= threshold and best_idx >= 0:
            centroid, members = clusters[best_idx]
            members.append(doc)
            # Update centroid as running mean.
            for k, v in vec.items():
                centroid[k] = (centroid.get(k, 0.0) * (len(members) - 1) + v) / len(members)
        elif len(clusters) < max_clusters:
            clusters.append((dict(vec), [doc]))
        else:
            # Force-attach to nearest cluster.
            if best_idx >= 0:
                clusters[best_idx][1].append(doc)
    return [members for _centroid, members in clusters if members]


def salience_rank(store: KnowledgeStore, k: int = 20) -> list[tuple[Chunk, float]]:
    """Rank chunks by 'is this saying something specific?' — TF-IDF stand-in."""
    df = store.df
    n = max(1, len(store.chunks))
    scored: list[tuple[Chunk, float]] = []
    for chunk in store.chunks.values():
        toks = _tokenize(chunk.text)
        if not toks:
            continue
        c = Counter(toks)
        score = 0.0
        for tok, tf in c.items():
            d = df.get(tok, 1)
            idf = math.log(1 + n / d)
            score += tf * idf
        score /= max(1, len(toks))
        scored.append((chunk, score))
    scored.sort(key=lambda x: -x[1])
    return scored[:k]


def taxonomy_tag(store: KnowledgeStore) -> dict[str, list[str]]:
    """Tag every document with motifs/themes from the analyze module."""
    out: dict[str, list[str]] = {}
    for doc in store.documents.values():
        a = analyze_text(doc.text)
        tags: list[str] = []
        for m, _w in list(a.motifs.items())[:3]:
            tags.append(f"motif:{m}")
        for t, _w in list(a.themes.items())[:3]:
            tags.append(f"theme:{t}")
        doc.tags = list(dict.fromkeys((doc.tags or []) + tags))
        out[doc.id] = doc.tags
    return out


def topic_overview(store: KnowledgeStore, k: int = 8) -> dict[str, list[str]]:
    """Group documents into named clusters and label them by top motifs."""
    clusters = cluster_documents(store)
    out: dict[str, list[str]] = {}
    for i, members in enumerate(clusters[:k]):
        joined = " ".join(m.text for m in members)
        a = analyze_text(joined)
        label_bits = [m for m, _ in list(a.motifs.items())[:2]]
        label = "+".join(label_bits) if label_bits else f"cluster_{i + 1}"
        out[label] = [m.id for m in members]
    return out


def co_occurrence(store: KnowledgeStore, window: int = 3) -> dict[tuple[str, str], int]:
    """Window-based co-occurrence over content words across all chunks."""
    co: Counter[tuple[str, str]] = Counter()
    for chunk in store.chunks.values():
        toks = _tokenize(chunk.text)
        for i, a in enumerate(toks):
            for b in toks[i + 1:i + 1 + window]:
                if a == b:
                    continue
                key = tuple(sorted([a, b]))
                co[key] += 1
    return dict(co)
