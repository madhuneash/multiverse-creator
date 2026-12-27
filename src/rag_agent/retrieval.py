"""Hybrid retrieval: Qdrant semantic search + cross-encoder rerank + 1-hop graph lookup."""
from __future__ import annotations

from itertools import zip_longest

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
        candidates: int | None = None, needs: list[str] | None = None,
    ) -> list[Passage]:
        """Multi-query search. `balance` guarantees each book a share, for comparisons.

        `needs` are the separate things being asked. Each gets its own deep candidate pool and its
        own ranking, and passages are taken in turn, so one half of a two-part question cannot
        crowd out the other. The depth matters: the vector search often puts the passage that
        explains something around 20th, and only the reranker recognises it.
        """
        queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
        if not queries or not book_ids:
            return []
        limit = candidates or get_settings().rerank_candidates
        groups = [[b] for b in book_ids] if balance and len(book_ids) > 1 else [book_ids]
        needs = [n for n in dict.fromkeys(n.strip() for n in needs or []) if n]
        if needs:
            deep, extra = min(limit, 2 * limit // len(needs)) // len(groups), 4
        else:
            needs = queries[:1]
            deep = extra = max(4, limit // (len(queries) * len(groups)))

        def find(q: str, n: int) -> list[Passage]:
            return [p for g in groups for p in self.store.search(q, g, n)]

        shared = [p for q in queries if q not in needs for p in find(q, extra)]
        best: dict[tuple[str, int], Passage] = {}
        rankings: list[list[tuple[str, int]]] = []
        for n in needs:
            pool = {(p.book_id, p.chunk_index): p for p in [*find(n, deep), *shared]}
            scores = dict(zip(pool, self.reranker.score(n, [p.text for p in pool.values()])))
            for key, p in pool.items():
                kept = best.setdefault(key, p.model_copy(update={"score": scores[key]}))
                kept.score = max(kept.score, scores[key])
            rankings.append(sorted(pool, key=lambda k: -scores[k]))
        turns = [k for tier in zip_longest(*rankings) for k in tier if k is not None]
        passages = [best[k] for k in dict.fromkeys(turns)]
        if len(groups) == 1:
            return passages[:top_k]
        share = max(1, top_k // len(groups))
        chosen = [p for g in groups for p in [x for x in passages if x.book_id == g[0]][:share]]
        chosen += [p for p in passages if p not in chosen][: max(0, top_k - len(chosen))]
        return chosen

    def graph_facts(self, text: str, book_ids: list[str], limit: int = 15) -> list[GraphFact]:
        """1-hop relationships of every known entity mentioned in the text."""
        facts: list[GraphFact] = []
        per_book = max(4, limit // max(1, len(book_ids)))
        for b in book_ids:
            g = self.library.graph(b)
            facts += one_hop(g, match_entities(g, text)[:5], per_book)
        return facts[:limit]
