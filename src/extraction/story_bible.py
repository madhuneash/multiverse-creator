"""Map-reduce extraction: section notes -> StoryBible + knowledge graph.

Anything described as verbatim (style exemplars, dialogue quotes) is copied from or checked
against the source text by code. The model only chooses; it never retypes.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel

from src.config import get_settings
from src.llm import LLMOutputError, generate_structured, generate_text
from src.models import (
    BookMeta, Chapter, CharacterProfile, ProseStyleGuide, SceneNotes, SectionNotes, Str, StrList, StoryBible,
)
from src.storage.graph_store import build_graph
from src.storage.library import Library
from src.utils import bullets, est_tokens, fit_tokens, norm

Progress = Callable[[float, str], None]

MAP_SYSTEM = (
    "You are a meticulous literary analyst. Record only what the given text states. "
    "Never use outside knowledge of the book. Use each character's fullest name as it appears."
)
REDUCE_SYSTEM = (
    "You are a senior story editor building a reference bible for a novel. "
    "Use only the supplied notes. Be specific and concrete, never generic."
)
_TITLES = {"mr", "mrs", "ms", "miss", "dr", "sir", "lady", "lord", "master", "professor", "captain",
           "king", "queen", "prince", "princess", "the", "aunt", "uncle", "father", "mother"}
_PRONOUNS = {"i", "he", "she", "they", "we", "you", "it", "narrator", "unknown", "unnamed", "man", "woman",
             "boy", "girl", "crowd", "people", "everyone", "someone", "author", "none", "n a"}


# --- Map ------------------------------------------------------------------------------------
def make_windows(chapters: list[Chapter], size: int) -> list[tuple[int, str]]:
    """Group paragraphs into windows that never cross a chapter boundary."""
    windows: list[tuple[int, str]] = []
    for ch in chapters:
        parts: list[str] = [""]
        for para in ch.text.split("\n\n"):
            for piece in (para[i : i + size] for i in range(0, max(1, len(para)), size)):
                if parts[-1] and len(parts[-1]) + len(piece) > size:
                    parts.append("")
                parts[-1] = f"{parts[-1]}\n\n{piece}".strip()
        if len(parts) > 1 and len(parts[-1]) < size * 0.2:
            tail = parts.pop()
            parts[-1] += "\n\n" + tail
        windows.extend((ch.num, p) for p in parts if p)
    return windows


def verify_quotes(notes: SceneNotes, source: str) -> None:
    """Drop dialogue the model altered or invented."""
    hay = norm(source)
    notes.dialogue_quotes = [
        q for q in notes.dialogue_quotes
        if 3 <= len(q.quote.split()) <= 80 and norm(q.quote) in hay and norm(q.speaker)
    ]


def map_phase(
    book: BookMeta, chapters: list[Chapter], library: Library, progress: Progress,
) -> list[SectionNotes]:
    """Extract notes per window, saving after each so an interrupted run resumes."""
    windows = make_windows(chapters, get_settings().map_window_chars)
    notes = library.notes(book.book_id)
    done = {n.window for n in notes}
    for i, (chapter, text) in enumerate(windows):
        progress(i / len(windows), f"Reading section {i + 1}/{len(windows)} (chapter {chapter})")
        if i in done:
            continue
        prompt = (
            f"Book: {book.title}\nChapter: {chapter}\n\n<text>\n{text}\n</text>\n\n"
            "Extract structured notes from the text above:\n"
            "- summary: 3-5 sentences\n"
            "- characters: every active named character, what they do, and abilities they show\n"
            "- key_events: the events that matter to the plot\n"
            "- mechanics: rules, costs and limits of any magic, technology or system (empty if none)\n"
            "- themes: underlying themes\n"
            "- dialogue_quotes: up to 5 distinctive spoken lines copied EXACTLY, with the speaker\n"
            "- relations: up to 12 links between characters, powers, factions, locations and items"
        )
        try:
            scene = generate_structured(SceneNotes, MAP_SYSTEM, prompt)
        except LLMOutputError:
            # One stubborn section must not lose the book: keep a plain summary instead.
            scene = SceneNotes(summary=generate_text(MAP_SYSTEM, f"Summarise in 5 sentences:\n\n{text}", 0.2))
        verify_quotes(scene, text)
        notes.append(SectionNotes(chapter_num=chapter, window=i, **scene.model_dump()))
        library.save_notes(book.book_id, notes)
    return sorted(notes, key=lambda n: n.window)


# --- Character aggregation ------------------------------------------------------------------
@dataclass
class CharacterDossier:
    name: str
    mentions: int = 0
    aliases: set[str] = field(default_factory=set)
    actions: list[str] = field(default_factory=list)
    abilities: list[str] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)


def _tokens(name: str) -> frozenset[str]:
    return frozenset(t for t in norm(name).split() if t not in _TITLES)


def canonical_names(notes: list[SectionNotes]) -> dict[str, str]:
    """Map name variants ('Potter', 'Mr. Harry Potter') to one canonical name.

    A short form is merged only when exactly one longer name contains it.
    """
    counts: Counter[str] = Counter()
    display: dict[str, Counter[str]] = defaultdict(Counter)
    for n in notes:
        # Speakers and relations often use short forms that never appear in the character list.
        names = [c.name for c in n.characters] + [q.speaker for q in n.dialogue_quotes]
        names += [r.source for r in n.relations if r.source_type.lower() == "character"]
        names += [r.target for r in n.relations if r.target_type.lower() == "character"]
        for name in names:
            key = norm(name)
            if key and key not in _PRONOUNS and len(key) <= 60:
                counts[key] += 1
                display[key][name.strip()] += 1
    toks = {k: _tokens(k) for k in counts}
    mapping: dict[str, str] = {}
    for k in counts:
        longer = [o for o in counts if o != k and toks[k] and toks[k] < toks[o]]
        # Keep only maximal names, e.g. prefer "a b c" over "a b".
        maximal = [o for o in longer if not any(toks[o] < toks[p] for p in longer)]
        same = [o for o in counts if toks[k] and toks[o] == toks[k]]
        target = maximal[0] if len({toks[o] for o in maximal}) == 1 else k
        if target == k and len(same) > 1:
            target = max(same, key=lambda o: (counts[o], o))
        elif target != k:
            peers = [o for o in counts if toks[o] == toks[target]]
            target = max(peers, key=lambda o: (counts[o], o))
        mapping[k] = display[target].most_common(1)[0][0]
    return mapping


def build_dossiers(notes: list[SectionNotes], canonical: dict[str, str]) -> list[CharacterDossier]:
    """Collect everything known about each character, most prominent first."""
    people: dict[str, CharacterDossier] = {}
    for n in notes:
        for c in n.characters:
            if not (name := canonical.get(norm(c.name))):
                continue
            d = people.setdefault(name, CharacterDossier(name))
            d.mentions += 1
            if c.name.strip() != name:
                d.aliases.add(c.name.strip())
            if c.actions:
                d.actions.append(f"Ch{n.chapter_num}: {c.actions}")
            d.abilities += [a for a in c.abilities if a not in d.abilities]
        for q in n.dialogue_quotes:
            name = canonical.get(norm(q.speaker))
            if name in people and q.quote not in people[name].quotes:
                people[name].quotes.append(q.quote.strip(' "“”'))
    return sorted(people.values(), key=lambda d: (-d.mentions, -len(d.actions)))


def pick_quotes(quotes: list[str], n: int = 3) -> list[str]:
    """Prefer quotes long enough to show voice, spread across the book."""
    good = [q for q in quotes if 6 <= len(q.split()) <= 45] or quotes
    if len(good) <= n:
        return good + [q for q in quotes if q not in good][: n - len(good)]
    step = len(good) / n
    return [max(good[int(i * step): int((i + 1) * step)], key=lambda q: len(set(q.split()))) for i in range(n)]


# --- Reduce ---------------------------------------------------------------------------------
class _WorldSynthesis(BaseModel):
    """Whole-book synthesis."""
    synopsis: Str
    setting: Str
    core_themes: StrList
    world_rules: StrList


class _StyleSynthesis(BaseModel):
    """Prose style analysis."""
    tone: Str
    pacing: Str
    vocabulary: Str
    point_of_view: Str
    best_passage_numbers: list[int]


class _CharacterSynthesis(BaseModel):
    """Profile of one character."""
    role: Str
    core_motivation: Str
    abilities: StrList
    flaws: StrList
    background: Str


def condense(parts: list[str], budget: int) -> str:
    """Hierarchically summarise parts until they fit the token budget."""
    while est_tokens("\n\n".join(parts)) > budget and len(parts) > 1:
        groups: list[list[str]] = [[]]
        limit = max(budget // 2, 1500)
        for p in parts:
            if groups[-1] and est_tokens("\n\n".join([*groups[-1], p])) > limit:
                groups.append([])
            groups[-1].append(p)
        if len(groups) >= len(parts):  # cannot group further
            break
        parts = [
            generate_text(REDUCE_SYSTEM, "\n\n".join(g) + "\n\nCondense these notes to under 350 words. Keep names, "
                          "turning points, themes and every rule of magic, technology or systems.", 0.2)
            for g in groups
        ]
    return fit_tokens("\n\n".join(parts), budget)


def style_candidates(chapters: list[Chapter], n: int = 12) -> list[str]:
    """Real paragraphs of useful length, sampled evenly across the book."""
    paras = [
        p.strip() for ch in chapters for p in ch.text.split("\n\n")
        if 350 <= len(p.strip()) <= 1100 and re.search(r"[.!?][\"”’']?$", p.strip())
    ]
    if len(paras) < 3:
        # Short-paragraph books: slice runs of whole sentences straight out of the source.
        paras = []
        for ch in chapters:
            start = 0
            for m in re.finditer(r"[.!?][\"”’']?(?=\s|$)", ch.text):
                if m.end() - start >= 350:
                    paras.append(ch.text[start : m.end()].strip()[:1500])
                    start = m.end()
            if start == 0 and ch.text.strip():
                paras.append(ch.text.strip()[:1500])
    if len(paras) <= n:
        return paras
    return [paras[int(i * len(paras) / n)] for i in range(n)]


def reduce_phase(
    book: BookMeta, chapters: list[Chapter], notes: list[SectionNotes],
    canonical: dict[str, str], progress: Progress,
) -> StoryBible:
    s = get_settings()
    budget = min(s.prompt_budget() - 1200, 16000)
    dossiers = build_dossiers(notes, canonical)[: s.max_major_characters]
    steps = 2 + len(dossiers)

    progress(0, "Synthesising themes and world rules")
    parts = []
    for n in notes:
        mech = "; ".join(f"{m.name}: {m.description}" for m in n.mechanics)
        parts.append(f"[Chapter {n.chapter_num}] {n.summary}"
                     + (f"\nMechanics: {mech}" if mech else "")
                     + (f"\nThemes: {', '.join(n.themes)}" if n.themes else ""))
    digest = condense(parts, budget)
    world = generate_structured(
        _WorldSynthesis, REDUCE_SYSTEM,
        f"Notes on '{book.title}':\n\n{digest}\n\nWrite:\n- synopsis: one paragraph\n"
        "- setting: place, era and social order\n- core_themes: 4-7 overarching themes\n"
        "- world_rules: 5-12 laws of the world, including costs and limits of any magic, technology or "
        "system. For realistic fiction give its social and practical rules.",
    )

    progress(1 / steps, "Analysing prose style")
    cands = style_candidates(chapters)
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(cands, 1))
    style = generate_structured(
        _StyleSynthesis, REDUCE_SYSTEM,
        f"Passages from '{book.title}':\n\n{fit_tokens(numbered, budget)}\n\nDescribe the author's tone, pacing "
        "(sentence rhythm, scene length), vocabulary and point_of_view (person and tense). Then list the numbers of "
        "the 3 passages that best show the style in best_passage_numbers.",
    )
    picks = list(dict.fromkeys(i - 1 for i in style.best_passage_numbers if 0 < i <= len(cands)))
    picks += [i for i in range(len(cands)) if i not in picks]
    guide = ProseStyleGuide(
        tone=style.tone, pacing=style.pacing, vocabulary=style.vocabulary,
        point_of_view=style.point_of_view, exemplars=[cands[i] for i in picks[:3]],
    )

    characters: list[CharacterProfile] = []
    for i, d in enumerate(dossiers):
        progress((2 + i) / steps, f"Profiling {d.name}")
        prof = generate_structured(
            _CharacterSynthesis, REDUCE_SYSTEM,
            f"Book: {book.title}\nSynopsis: {world.synopsis}\n\nEverything recorded about {d.name}:\n"
            f"{fit_tokens(bullets(d.actions), budget // 2)}\n\nAbilities seen: {', '.join(d.abilities[:30]) or 'none'}\n"
            f"Lines spoken:\n{bullets(d.quotes[:12])}\n\nProfile {d.name}: role in the story (say 'protagonist' or "
            "'antagonist' where true), core_motivation, abilities, flaws, and a 2-sentence background.",
        )
        characters.append(CharacterProfile(
            name=d.name, aliases=sorted(d.aliases), signature_quotes=pick_quotes(d.quotes),
            source_book_id=book.book_id, source_book_title=book.title, **prof.model_dump(),
        ))
    return StoryBible(
        book_id=book.book_id, book_title=book.title, prose_style_guide=guide, major_characters=characters,
        **world.model_dump(),
    )


def extract_story_bible(book: BookMeta, library: Library, progress: Progress) -> StoryBible:
    """Full map-reduce for one book. Saves notes, graph and bible."""
    chapters = library.chapters(book.book_id)
    notes = map_phase(book, chapters, library, lambda f, m: progress(f * 0.8, m))
    canonical = canonical_names(notes)
    library.save_graph(book.book_id, build_graph(book, notes, canonical))
    bible = reduce_phase(book, chapters, notes, canonical, lambda f, m: progress(0.8 + f * 0.2, m))
    library.save_bible(bible)
    book.bible_ready = True
    library.save_meta(book)
    progress(1.0, "Story bible ready")
    return bible
