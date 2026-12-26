"""Wires the backend together for the UI and for scripts."""
from __future__ import annotations

from dataclasses import dataclass

from src.config import get_settings
from src.generation.project_store import ProjectStore
from src.jobs import JobRunner
from src.rag_agent.retrieval import HybridRetriever
from src.storage.embeddings import Embedder, Reranker
from src.storage.library import Library
from src.storage.vector_store import VectorStore


@dataclass
class Services:
    library: Library
    store: VectorStore
    retriever: HybridRetriever
    projects: ProjectStore
    jobs: JobRunner

    def delete_book(self, book_id: str) -> None:
        self.store.delete_book(book_id)
        self.library.delete(book_id)


def create_services() -> Services:
    data = get_settings().data_dir
    library = Library(data / "books")
    store = VectorStore(data / "qdrant", Embedder())
    return Services(library, store, HybridRetriever(store, Reranker(), library),
                    ProjectStore(data / "novels"), JobRunner())
