"""CPU-only embedding and reranking, leaving all GPU memory to the LLM."""
from __future__ import annotations

import threading
from collections.abc import Callable

from src.config import get_settings


def _model_kwargs() -> dict:
    """Half-size weights where the CPU supports them natively: less memory, faster, same ranking."""
    import torch
    supported = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    return {"torch_dtype": torch.bfloat16} if supported and supported() else {}


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or get_settings().embedding_model
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import, so deferred
            self._model = SentenceTransformer(self.model_name, device="cpu", model_kwargs=_model_kwargs())
            # Chunks are ~400 tokens; bge-m3's 8192 default only wastes time and memory.
            self._model.max_seq_length = min(self._model.max_seq_length or 1024, 1024)
        return self._model

    def embed(self, texts: list[str], progress: Callable[[float], None] | None = None) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 16):
            with self._lock:
                vecs = self.model.encode(texts[i : i + 16], normalize_embeddings=True, show_progress_bar=False)
            out.extend(v.tolist() for v in vecs)
            if progress:
                progress(min(1.0, (i + 16) / len(texts)))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


class Reranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or get_settings().reranker_model
        self._model = None
        self._lock = threading.Lock()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name, device="cpu", max_length=768,
                                           model_kwargs=_model_kwargs())
            return [float(x) for x in self._model.predict([(query, t) for t in texts], batch_size=8,
                                                          show_progress_bar=False)]
