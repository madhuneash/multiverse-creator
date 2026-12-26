"""NetworkX knowledge graph, one JSON file per book."""
from __future__ import annotations

from pathlib import Path

import networkx as nx

from src.models import BookMeta, GraphFact, SectionNotes
from src.utils import norm, read_json, write_json


def build_graph(book: BookMeta, notes: list[SectionNotes], canonical: dict[str, str]) -> nx.MultiDiGraph:
    """Build Entity -> Relationship -> Entity links. `canonical` maps name variants to one name."""
    g = nx.MultiDiGraph(book_id=book.book_id, book_title=book.title)

    def node(name: str, kind: str) -> str | None:
        name = canonical.get(norm(name), name.strip())
        key = norm(name)
        if not key or len(key) > 80:
            return None
        if key not in g:
            g.add_node(key, name=name, type=kind.lower().strip() or "other", mentions=0)
        g.nodes[key]["mentions"] += 1
        return key

    def link(a: str | None, rel: str, b: str | None, chapter: int) -> None:
        if not a or not b or a == b or not rel.strip():
            return
        rel = rel.strip().lower()
        if g.has_edge(a, b, key=rel):
            chapters = g[a][b][rel]["chapters"]
            if chapter not in chapters:
                chapters.append(chapter)
        else:
            g.add_edge(a, b, key=rel, chapters=[chapter])

    for n in notes:
        for m in n.mechanics:
            key = node(m.name, "power")
            if key and m.description and not g.nodes[key].get("description"):
                g.nodes[key]["description"] = m.description
        for c in n.characters:
            key = node(c.name, "character")
            for ability in c.abilities:
                if len(ability) <= 80:
                    link(key, "has ability", node(ability, "power"), n.chapter_num)
        for r in n.relations:
            link(node(r.source, r.source_type), r.relation, node(r.target, r.target_type), n.chapter_num)
    return g


def save_graph(g: nx.MultiDiGraph, path: Path) -> None:
    write_json(path, nx.node_link_data(g, edges="edges"))


def load_graph(path: Path) -> nx.MultiDiGraph:
    if not path.exists():
        return nx.MultiDiGraph()
    return nx.node_link_graph(read_json(path), directed=True, multigraph=True, edges="edges")


def match_entities(g: nx.MultiDiGraph, text: str) -> list[str]:
    """Nodes whose full name, or distinctive part of a character name, appears in the text."""
    hay = f" {norm(text)} "
    found = []
    for key, data in g.nodes(data=True):
        parts = [p for p in key.split() if len(p) > 3] if data.get("type") == "character" else []
        if f" {key} " in hay or any(f" {p} " in hay for p in parts):
            found.append(key)
    return sorted(found, key=lambda k: -g.nodes[k].get("mentions", 0))


def one_hop(g: nx.MultiDiGraph, keys: list[str], limit: int = 15) -> list[GraphFact]:
    """All direct relationships of the given nodes, best attested first."""
    facts: dict[tuple, GraphFact] = {}
    for k in keys:
        if k not in g:
            continue
        for a, b, rel, data in [*g.out_edges(k, keys=True, data=True), *g.in_edges(k, keys=True, data=True)]:
            facts[(a, rel, b)] = GraphFact(
                source=g.nodes[a]["name"], relation=rel, target=g.nodes[b]["name"],
                book_id=g.graph.get("book_id", ""), book_title=g.graph.get("book_title", ""),
                chapters=sorted(data["chapters"]),
            )
    return sorted(facts.values(), key=lambda f: -len(f.chapters))[:limit]
