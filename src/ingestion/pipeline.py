"""End-to-end ingestion: load -> clean -> chunk -> embed -> story bible."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

from src.extraction.story_bible import extract_story_bible
from src.ingestion.chunking import chunk_chapters
from src.ingestion.loaders import IngestionError, WebMode, load_pdf, load_url
from src.models import BookMeta, Chapter
from src.storage.library import Library
from src.storage.vector_store import VectorStore
from src.utils import slugify

Progress = Callable[[float, str], None]


def _register(library: Library, title: str, source: str, chapters: list[Chapter]) -> BookMeta:
    if not chapters:
        raise IngestionError("No readable chapters were found in that source.")
    title = " ".join(re.sub(r"[\[\]]", " ", title).split())[:120] or "Untitled"  # brackets would break citations
    digest = hashlib.sha256("".join(c.text for c in chapters).encode()).hexdigest()[:8]
    book_id = f"{slugify(title, 24)}-{digest}"
    if existing := library.get(book_id):  # same content: resume instead of duplicating
        return existing
    chunks = chunk_chapters(book_id, title, chapters)
    if not chunks:
        raise IngestionError("The source text is too short to index.")
    library.save_text(book_id, chapters, chunks)
    meta = BookMeta(
        book_id=book_id, number=library.next_number(), title=title, source=source,
        num_chapters=len(chapters), num_chunks=len(chunks),
    )
    library.save_meta(meta)
    return meta


def process_book(meta: BookMeta, library: Library, store: VectorStore, progress: Progress) -> BookMeta:
    """Run whichever stages are still missing. Safe to call again after a failure."""
    if not meta.vectors_ready:
        progress(0.05, "Loading the embedding model (downloaded on first use)")
        store.index(library.chunks(meta.book_id),
                    lambda f: progress(0.05 + 0.2 * f, f"Embedding {meta.num_chunks} chunks on CPU"))
        meta.vectors_ready = True
        library.save_meta(meta)
    if not meta.bible_ready:
        extract_story_bible(meta, library, lambda f, m: progress(0.25 + 0.75 * f, m))
    progress(1.0, f"'{meta.title}' is ready")
    return meta


def ingest_pdf(path: Path, title: str, library: Library, store: VectorStore, progress: Progress) -> BookMeta:
    progress(0.01, f"Parsing {path.name}")
    found, chapters = load_pdf(path)
    return process_book(_register(library, title.strip() or found, path.name, chapters), library, store, progress)


def ingest_url(
    url: str, title: str, mode: WebMode, library: Library, store: VectorStore, progress: Progress,
) -> BookMeta:
    progress(0.01, f"Fetching {url}")
    found, chapters = load_url(url, mode, progress=lambda f, m: progress(0.05 * f, m))
    return process_book(_register(library, title.strip() or found, url, chapters), library, store, progress)


def rebuild_bible(meta: BookMeta, library: Library, store: VectorStore, progress: Progress) -> BookMeta:
    """Discard cached notes and extract again, e.g. after switching to a better model."""
    library.clear_notes(meta.book_id)
    meta.bible_ready = False
    library.save_meta(meta)
    return process_book(meta, library, store, progress)
