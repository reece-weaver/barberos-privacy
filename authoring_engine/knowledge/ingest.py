"""Knowledge ingestion: text, file, directory.

Designed to be permissive and offline-safe. URLs are not fetched here; pass
fetched text via `ingest_text`. Network ingestion lives in a separate adapter
layer (not included) so this stays portable.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from .store import Document, KnowledgeStore


_TEXT_EXTS = {".txt", ".md", ".rst", ".markdown", ".text", ".story", ".log"}


def _doc_id(source: str, text: str) -> str:
    h = hashlib.blake2s((source + "|" + text[:200]).encode(), digest_size=8).hexdigest()
    return f"d_{h}"


def ingest_text(
    store: KnowledgeStore,
    text: str,
    *,
    title: str = "untitled",
    source: str = "inline",
    tags: Iterable[str] = (),
    license: str = "",
    language: str = "en",
    provenance: dict | None = None,
) -> Document:
    text = (text or "").strip()
    if not text:
        raise ValueError("empty text")
    doc = Document(
        id=_doc_id(source, text),
        title=title,
        source=source,
        text=text,
        license=license,
        language=language,
        provenance=provenance or {},
        tags=list(tags),
    )
    store.add_document(doc)
    return doc


def ingest_file(store: KnowledgeStore, path: str | Path, **kwargs) -> Document:
    p = Path(path)
    if p.suffix.lower() not in _TEXT_EXTS:
        raise ValueError(f"unsupported file extension: {p.suffix}")
    text = p.read_text(encoding="utf-8", errors="replace")
    return ingest_text(
        store,
        text,
        title=kwargs.pop("title", p.stem),
        source=kwargs.pop("source", str(p)),
        **kwargs,
    )


def ingest_directory(
    store: KnowledgeStore,
    path: str | Path,
    *,
    recursive: bool = True,
    tags: Iterable[str] = (),
) -> list[Document]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    docs: list[Document] = []
    pattern = "**/*" if recursive else "*"
    for f in p.glob(pattern):
        if not f.is_file():
            continue
        if f.suffix.lower() not in _TEXT_EXTS:
            continue
        try:
            docs.append(ingest_file(store, f, tags=tags))
        except Exception:
            continue
    return docs
