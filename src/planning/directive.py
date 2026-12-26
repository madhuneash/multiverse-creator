"""DirectiveInterpreter: turns free-text directives into powers bound to a character."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel

from src.config import get_settings
from src.llm import generate_structured
from src.models import BookMeta, GraftedPower, Str, StrList
from src.rag_agent.retrieval import HybridRetriever
from src.storage.library import Library
from src.utils import bullets, fit_tokens, norm


class DirectiveItem(BaseModel):
    """One instruction found in the user's directive."""
    kind: Literal["power_graft", "story_instruction"]
    instruction: Str
    power_name: Str = ""
    source_book: Str = ""
    target_character: Str = ""
    user_modifications: StrList = []


class ParsedDirective(BaseModel):
    """Every instruction in the user's directive."""
    items: list[DirectiveItem]


class _Mechanics(BaseModel):
    """Mechanics of a power as shown in the source text."""
    found_in_source: bool
    mechanics: StrList
    limits: StrList
    progression: StrList


class _Reconciled(BaseModel):
    """A power's rules after the author's changes."""
    mechanics: StrList
    limits: StrList
    progression: StrList


def reconcile_overrides(power: GraftedPower) -> None:
    """Rewrite source rules that contradict the author's changes.

    Without this, "unlimited storage" would sit beside the source's "10 slots per level" and the
    drafts would follow the source.
    """
    if not power.user_overrides or not (power.mechanics or power.limits or power.progression):
        return
    r = generate_structured(
        _Reconciled, "You are a continuity editor. The author's changes always win over the source book.",
        f"Power: {power.name}\n\nRules from the source book:\nMechanics:\n{bullets(power.mechanics)}\n"
        f"Limits:\n{bullets(power.limits)}\nProgression:\n{bullets(power.progression)}\n\n"
        f"AUTHOR'S CHANGES:\n{bullets(power.user_overrides)}\n\nReturn the rules as they stand after the changes. "
        "Delete or rewrite every rule that contradicts a change, including its consequences: with unlimited "
        "storage there is no slot limit, no full state, no penalty for being full, and levels cannot add slots. "
        "If a display or counter is affected, state how it now looks, e.g. 'SLOTS shows only the number of items stored, such as SLOTS 12, never a maximum such as 12/20'. "
        "Copy every unaffected rule unchanged, and keep unrelated costs. Do not mention what was removed.",
        temperature=0.0, max_tokens=3000,
    )
    power.mechanics, power.limits, power.progression = r.mechanics, r.limits, r.progression


def resolve_book(ref: str, books: list[BookMeta]) -> BookMeta | None:
    """Resolve 'Book 1' by library number, otherwise by closest title."""
    if m := re.search(r"\bbook\s*#?\s*(\d+)\b", ref, re.I):
        if hit := next((b for b in books if b.number == int(m.group(1))), None):
            return hit
    key = norm(ref)
    if not key:
        return None
    for b in books:
        if norm(b.title) in key or (len(key) > 3 and key in norm(b.title)):
            return b
    best = max(books, key=lambda b: SequenceMatcher(None, key, norm(b.title)).ratio(), default=None)
    return best if best and SequenceMatcher(None, key, norm(best.title)).ratio() > 0.6 else None


def parse_directive(text: str, books: list[BookMeta]) -> list[DirectiveItem]:
    if not text.strip():
        return []
    listing = "\n".join(f"Book {b.number}: {b.title}" for b in books)
    parsed = generate_structured(
        ParsedDirective, "You convert an author's instructions into structured items. Add nothing of your own.",
        f"Library:\n{listing}\n\nAuthor's directive:\n\"{text}\"\n\nSplit it into items.\n"
        "- kind: 'power_graft' when a character should gain a power, ability, item or system; otherwise "
        "'story_instruction'\n- instruction: that instruction in full\n- power_name: short name of the power\n"
        "- source_book: the book it comes from, exactly as the author refers to it (blank if none)\n"
        "- target_character: who receives it ('MC' for the main character)\n"
        "- user_modifications: qualities the author adds, e.g. 'unlimited storage space'",
    )
    return parsed.items


def ground_power(
    item: DirectiveItem, directive: str, books: list[BookMeta], retriever: HybridRetriever, library: Library,
    bound_to: str,
) -> tuple[GraftedPower, str]:
    """Look up a power's exact mechanics in its source book. Returns (power, warning)."""
    name = item.power_name or item.instruction[:60]
    # The parser may drop "from Book 1"; the raw directive is unambiguous if it names one book.
    source = resolve_book(item.source_book, books)
    if source is None and len(set(re.findall(r"\bbook\s*#?\s*(\d+)", directive, re.I))) == 1:
        source = resolve_book(directive, books)
    power = GraftedPower(
        name=name, bound_to=bound_to, user_overrides=item.user_modifications,
        source_book_id=source.book_id if source else "", source_book_title=source.title if source else "",
    )
    if source is None:
        if item.source_book:
            return power, f"'{item.source_book}' matched no book in your library, so '{name}' uses only your description."
        return power, ""

    passages = retriever.search(
        [f"{name}: how it works, rules, limits and costs", f"using the {name}", item.instruction],
        [source.book_id], top_k=8,
    )
    facts = retriever.graph_facts(name, [source.book_id], 10)
    bible = library.bible(source.book_id)
    evidence = "\n\n".join(f"{p.citation}\n{p.text}" for p in passages)
    result = generate_structured(
        _Mechanics, "You document how a fictional power works, strictly from the evidence.",
        f"Power: {name}\n\nWorld rules of {source.title}:\n{bullets(bible.world_rules if bible else [])}\n\n"
        f"Relationships:\n{bullets([f.render() for f in facts])}\n\n"
        f"<passages>\n{fit_tokens(evidence, get_settings().prompt_budget() - 3500)}\n</passages>\n\n"
        f"Does the evidence show '{name}' or its clear equivalent? Set found_in_source accordingly. If found, list its "
        "mechanics (interface, activation, effects), limits (costs, restrictions) and progression (how it grows). "
        "If not found, leave the lists empty.",
    )
    if not result.found_in_source:
        return power, f"'{name}' was not found in '{source.title}', so it uses only your description."
    power.mechanics, power.limits, power.progression = result.mechanics, result.limits, result.progression
    reconcile_overrides(power)
    power.citations = list(dict.fromkeys(p.citation for p in passages[:5]))
    power.grounded = True
    return power, ""
