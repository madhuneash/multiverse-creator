"""Hybrid retrieval: Qdrant semantic search + cross-encoder rerank + 1-hop graph lookup."""
from __future__ import annotations

from src.config import get_settings
from src.models import GraphFact, Passage
from src.storage.embeddings import Reranker
from src.storage.graph_store import match_entities, one_hop
from src.storage.library import Library
from src.storage.vector_store import VectorStore


class HybridRetriever:
    def __init__(self, store: VectorStore, reranker: Reranker, library: Library):
        self.store, self.reranker, self.library = store, reranker, library

    def search(
        self, queries: list[str], book_ids: list[str], top_k: int = 8, balance: bool = False,
        candidates: int | None = None,
    ) -> list[Passage]:
        """Multi-query search. `balance` guarantees each book a share, for comparisons."""
        queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
        if not queries or not book_ids:
            return []
        limit = candidates or get_settings().rerank_candidates
        groups = [[b] for b in book_ids] if balance and len(book_ids) > 1 else [book_ids]
        per_call = max(4, limit // (len(queries) * len(groups)))
        pool: dict[tuple[str, int], Passage] = {}
        for q in queries:
            for g in groups:
                for p in self.store.search(q, g, per_call):
                    pool.setdefault((p.book_id, p.chunk_index), p)
        passages = list(pool.values())
        for p, s in zip(passages, self.reranker.score(queries[0], [p.text for p in passages])):
            p.score = s
        passages.sort(key=lambda p: -p.score)
        if len(groups) == 1:
            return passages[:top_k]
        share = max(1, top_k // len(groups))
        chosen = [p for g in groups for p in [x for x in passages if x.book_id == g[0]][:share]]
        chosen += [p for p in passages if p not in chosen][: max(0, top_k - len(chosen))]
        return sorted(chosen, key=lambda p: -p.score)

    def graph_facts(self, text: str, book_ids: list[str], limit: int = 15) -> list[GraphFact]:
        """1-hop relationships of every known entity mentioned in the text."""
        facts: list[GraphFact] = []
        per_book = max(4, limit // max(1, len(book_ids)))
        for b in book_ids:
            g = self.library.graph(b)
            facts += one_hop(g, match_entities(g, text)[:5], per_book)
        return facts[:limit]
