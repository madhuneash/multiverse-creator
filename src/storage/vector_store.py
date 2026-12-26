"""Qdrant in local on-disk mode."""
from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, FilterSelector, MatchAny, MatchValue, PointStruct, VectorParams,
)

from src.models import Chunk, Passage
from src.storage.embeddings import Embedder
from src.utils import slugify


class VectorStore:
    def __init__(self, path: Path, embedder: Embedder):
        path.mkdir(parents=True, exist_ok=True)
        try:
            # Streamlit runs each session in its own thread; our lock serialises access.
            self.client = QdrantClient(path=str(path), force_disable_check_same_thread=True)
        except RuntimeError as e:
            raise RuntimeError(
                "The vector database is already open in another process. Close the other "
                "Multiverse Creator window and try again."
            ) from e
        self.embedder = embedder
        # One collection per embedding model: vectors from different models are not comparable.
        self.collection = f"chunks_{slugify(embedder.model_name)}"
        self._lock = threading.RLock()

    def _exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def index(self, chunks: list[Chunk], progress: Callable[[float], None] | None = None) -> None:
        # The heading gives short dialogue chunks useful context.
        texts = [f"{c.book_title}, {c.chapter_title}\n{c.text}" for c in chunks]
        vectors = self.embedder.embed(texts, progress)
        with self._lock:
            if not self._exists():
                self.client.create_collection(
                    self.collection, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE)
                )
            points = [
                PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.book_id}:{c.chunk_index}")),
                            vector=v, payload=c.model_dump())
                for c, v in zip(chunks, vectors)
            ]
            for i in range(0, len(points), 256):
                self.client.upsert(self.collection, points[i : i + 256])

    def search(self, query: str, book_ids: list[str], limit: int) -> list[Passage]:
        vector = self.embedder.embed_query(query)
        with self._lock:
            if not self._exists() or not book_ids:
                return []
            hits = self.client.query_points(
                self.collection, query=vector, limit=limit, with_payload=True,
                query_filter=Filter(must=[FieldCondition(key="book_id", match=MatchAny(any=book_ids))]),
            ).points
        fields = Passage.model_fields.keys() - {"score"}
        return [Passage(score=h.score, **{k: h.payload[k] for k in fields}) for h in hits]

    def delete_book(self, book_id: str) -> None:
        with self._lock:
            if self._exists():
                self.client.delete(self.collection, points_selector=FilterSelector(
                    filter=Filter(must=[FieldCondition(key="book_id", match=MatchValue(value=book_id))])))
