"""Novel projects on disk: outline, per-chapter checkpoints and chapter text."""
from __future__ import annotations

import uuid
from pathlib import Path

from src.models import MasterOutline, NovelState
from src.utils import read_json, slugify, write_json, write_text


class ProjectStore:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _dir(self, pid: str) -> Path:
        return self.root / pid

    def create(self, outline: MasterOutline) -> str:
        pid = f"{slugify(outline.title, 24)}-{uuid.uuid4().hex[:6]}"
        self.save_outline(pid, outline)
        return pid

    def list_projects(self) -> list[str]:
        paths = sorted(self.root.glob("*/outline.json"), key=lambda p: -p.stat().st_mtime)
        return [p.parent.name for p in paths]

    def save_outline(self, pid: str, outline: MasterOutline) -> None:
        write_json(self._dir(pid) / "outline.json", outline.model_dump())

    def load_outline(self, pid: str) -> MasterOutline:
        return MasterOutline.model_validate(read_json(self._dir(pid) / "outline.json"))

    def _snapshot(self, pid: str, completed: int) -> Path:
        return self._dir(pid) / "state" / f"{completed:03d}.json"

    def completed(self, pid: str) -> int:
        """Number of finished chapters: the latest snapshot whose chapter text also exists."""
        n = 0
        while self._snapshot(pid, n + 1).exists() and self._chapter(pid, n + 1).exists():
            n += 1
        return n

    def _chapter(self, pid: str, n: int) -> Path:
        return self._dir(pid) / "chapters" / f"{n:03d}.md"

    def checkpoint(self, state: NovelState, chapter: int, title: str, text: str) -> None:
        """Save the chapter first and the state last, so a state never lacks its chapter."""
        write_text(self._chapter(state.project_id, chapter), f"# Chapter {chapter}: {title}\n\n{text.strip()}\n")
        write_json(self._snapshot(state.project_id, chapter), state.model_dump(exclude={"outline"}))

    def load_state(self, pid: str) -> NovelState:
        """State after the last finished chapter, using the current (possibly edited) outline."""
        outline = self.load_outline(pid)
        done = self.completed(pid)
        if done == 0:
            return NovelState(project_id=pid, outline=outline)
        return NovelState.model_validate({**read_json(self._snapshot(pid, done)), "outline": outline})

    def rewind(self, pid: str, keep: int) -> None:
        """Discard every chapter after `keep`."""
        for n in range(self.completed(pid), keep, -1):
            self._snapshot(pid, n).unlink(missing_ok=True)
            self._chapter(pid, n).unlink(missing_ok=True)

    def chapters(self, pid: str) -> list[str]:
        return [self._chapter(pid, n).read_text(encoding="utf-8") for n in range(1, self.completed(pid) + 1)]
