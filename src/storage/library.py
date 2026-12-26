"""On-disk catalogue of ingested books and their derived artefacts."""
from __future__ import annotations

import shutil
from pathlib import Path

import networkx as nx

from src.models import BookMeta, Chapter, Chunk, SectionNotes, StoryBible
from src.storage.graph_store import load_graph, save_graph
from src.utils import read_json, write_json


class Library:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self._graphs: dict[str, tuple[float, nx.MultiDiGraph]] = {}

    def _dir(self, book_id: str) -> Path:
        return self.root / book_id

    def list_books(self) -> list[BookMeta]:
        metas = [BookMeta.model_validate(read_json(p)) for p in self.root.glob("*/meta.json")]
        return sorted(metas, key=lambda m: m.number)

    def get(self, book_id: str) -> BookMeta | None:
        p = self._dir(book_id) / "meta.json"
        return BookMeta.model_validate(read_json(p)) if p.exists() else None

    def next_number(self) -> int:
        return max((b.number for b in self.list_books()), default=0) + 1

    def save_meta(self, meta: BookMeta) -> None:
        write_json(self._dir(meta.book_id) / "meta.json", meta.model_dump())

    def save_text(self, book_id: str, chapters: list[Chapter], chunks: list[Chunk]) -> None:
        write_json(self._dir(book_id) / "chapters.json", [c.model_dump() for c in chapters])
        write_json(self._dir(book_id) / "chunks.json", [c.model_dump() for c in chunks])

    def chapters(self, book_id: str) -> list[Chapter]:
        return [Chapter.model_validate(c) for c in read_json(self._dir(book_id) / "chapters.json")]

    def chunks(self, book_id: str) -> list[Chunk]:
        return [Chunk.model_validate(c) for c in read_json(self._dir(book_id) / "chunks.json")]

    def notes(self, book_id: str) -> list[SectionNotes]:
        p = self._dir(book_id) / "notes.json"
        return [SectionNotes.model_validate(n) for n in read_json(p)] if p.exists() else []

    def save_notes(self, book_id: str, notes: list[SectionNotes]) -> None:
        write_json(self._dir(book_id) / "notes.json", [n.model_dump() for n in notes])

    def clear_notes(self, book_id: str) -> None:
        (self._dir(book_id) / "notes.json").unlink(missing_ok=True)

    def bible(self, book_id: str) -> StoryBible | None:
        p = self._dir(book_id) / "bible.json"
        return StoryBible.model_validate(read_json(p)) if p.exists() else None

    def save_bible(self, bible: StoryBible) -> None:
        write_json(self._dir(bible.book_id) / "bible.json", bible.model_dump())

    def graph(self, book_id: str) -> nx.MultiDiGraph:
        p = self._dir(book_id) / "graph.json"
        mtime = p.stat().st_mtime if p.exists() else 0.0
        cached = self._graphs.get(book_id)
        if not cached or cached[0] != mtime:
            cached = (mtime, load_graph(p))
            self._graphs[book_id] = cached
        return cached[1]

    def save_graph(self, book_id: str, g: nx.MultiDiGraph) -> None:
        save_graph(g, self._dir(book_id) / "graph.json")

    def delete(self, book_id: str) -> None:
        target = self._dir(book_id).resolve()
        if target.parent == self.root.resolve() and target.exists():
            shutil.rmtree(target)
        self._graphs.pop(book_id, None)
