"""Application settings, read once from .env / environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    base_url: str
    model_name: str
    api_key: str
    thinking: str            # "default" (server decides) | "off" | "on"
    presence_penalty: float | None  # None = server default
    num_ctx: int
    ollama_apply_num_ctx: bool
    max_output_tokens: int
    llm_timeout: float
    embedding_model: str
    reranker_model: str
    rerank_candidates: int
    map_window_chars: int
    max_major_characters: int
    data_dir: Path

    @property
    def server_root(self) -> str:
        """Base URL without the /v1 suffix, for native server endpoints."""
        url = self.base_url.rstrip("/")
        return url[:-3].rstrip("/") if url.endswith("/v1") else url

    def prompt_budget(self, output_tokens: int | None = None) -> int:
        """Tokens available for a prompt once output and a safety margin are reserved."""
        out = min(output_tokens or self.max_output_tokens, self.num_ctx // 2)
        return max(1024, int((self.num_ctx - out) * 0.92))


def _api_key() -> str:
    """LOCAL_API_KEY_FILE wins, so a key kept elsewhere never has to be copied into .env."""
    if path := os.getenv("LOCAL_API_KEY_FILE", "").strip():
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError as e:
            raise RuntimeError(f"Could not read LOCAL_API_KEY_FILE ({path}): {e.strerror}") from e
    return os.getenv("LOCAL_API_KEY", "").strip() or "local"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    if os.name == "nt" and not str(data_dir).startswith("\\\\"):
        # Extended-length form: book and database paths can exceed Windows' 260 characters.
        data_dir = Path("\\\\?\\" + str(data_dir.resolve()))
    data_dir.mkdir(parents=True, exist_ok=True)
    ignore = data_dir / ".gitignore"
    if not ignore.exists():  # book text and drafts must never be committed by accident
        ignore.write_text("*\n", encoding="utf-8")
    penalty = os.getenv("LLM_PRESENCE_PENALTY", "").strip()
    return Settings(
        base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
        model_name=os.getenv("LOCAL_MODEL_NAME", "auto").strip() or "auto",
        api_key=_api_key(),
        thinking=os.getenv("LLM_THINKING", "default").strip().lower(),
        presence_penalty=float(penalty) if penalty else None,
        num_ctx=int(os.getenv("NUM_CTX", "32768")),
        ollama_apply_num_ctx=_bool("OLLAMA_APPLY_NUM_CTX", True),
        max_output_tokens=int(os.getenv("MAX_OUTPUT_TOKENS", "8192")),
        llm_timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", "1200")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        rerank_candidates=int(os.getenv("RERANK_CANDIDATES", "20")),
        map_window_chars=int(os.getenv("MAP_WINDOW_CHARS", "14000")),
        max_major_characters=int(os.getenv("MAX_MAJOR_CHARACTERS", "8")),
        data_dir=data_dir,
    )
