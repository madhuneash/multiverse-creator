"""Small helpers shared across modules."""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

CHARS_PER_TOKEN = 3.6  # conservative for English prose


def est_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def fit_tokens(text: str, max_tokens: int) -> str:
    """Trim text to a token budget at a clean boundary."""
    limit = max(0, int(max_tokens * CHARS_PER_TOKEN))
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = max(cut.rfind("\n"), cut.rfind(". "))
    return (cut[: boundary + 1] if boundary > limit * 0.6 else cut).rstrip() + " [...]"


def word_count(text: str) -> int:
    return len(text.split())


def slugify(text: str, max_len: int = 40) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:max_len].strip("-") or "untitled"


def norm(text: str) -> str:
    """Normalise for matching: straight quotes, lower case, single spaces, no punctuation."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[’‘']s\b", "", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def write_text(path: Path, text: str) -> None:
    """Atomic write, so an interrupted run never leaves a half-written checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader or antivirus briefly holds the file
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def bullets(items: list[str], empty: str = "(none)") -> str:
    return "\n".join(f"- {i}" for i in items) if items else empty
