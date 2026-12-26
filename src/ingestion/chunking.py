"""Chapter-aware, scene-aware semantic chunking."""
from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.models import Chapter, Chunk

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 250

# Tried in order: scene break, paragraph, line, end of quoted speech, sentence, word.
SEPARATORS = [
    r"\n+\s*\* \* \*\s*\n+",
    r"\n\n+",
    r"\n",
    r"(?<=[.!?…][\"”’'])\s+",
    r"(?<=[.!?…])\s+",
    r"\s+",
    r"",
]


def chunk_chapters(book_id: str, book_title: str, chapters: list[Chapter]) -> list[Chunk]:
    """Split each chapter on its own, so no chunk ever crosses a chapter boundary."""
    splitter = RecursiveCharacterTextSplitter(
        separators=SEPARATORS, is_separator_regex=True, keep_separator="start",
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, strip_whitespace=True,
    )
    chunks: list[Chunk] = []
    for ch in chapters:
        for piece in splitter.split_text(ch.text):
            piece = re.sub(r"^(?:\* \* \*\s*)+|(?:\s*\* \* \*)+$", "", piece).strip()
            if len(piece) < 20:
                continue
            chunks.append(Chunk(
                book_id=book_id, book_title=book_title, chapter_num=ch.num,
                chapter_title=ch.title, chunk_index=len(chunks), text=piece,
            ))
    return chunks
