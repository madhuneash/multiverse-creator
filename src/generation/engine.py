"""Cyclic LangGraph novel engine.

retrieve_context -> draft_chapter -> voice_and_lore_critic -+-> draft_chapter  (score < 8, max 2 revisions)
       ^                                                    +-> update_memory -+-> END (finished or paused)
       +-----------------------------------------------------------------------+
"""
from __future__ import annotations

import re
from collections.abc import Callable

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from src.config import get_settings
from src.generation.project_store import ProjectStore
from src.llm import LLMOutputError, generate_structured, generate_text
from src.models import (
    CharacterState, ChapterBeat, Critique, NovelState, Str, StrList,
)
from src.planning.architect import TRAJECTORY_GUIDE, match_name, ownership, render_character
from src.rag_agent.retrieval import HybridRetriever
from src.utils import bullets, fit_tokens, norm, word_count

PASS_SCORE = 8.0
MAX_REVISIONS = 2
MIN_WORDS, MAX_WORDS = 1500, 2500
SUMMARY_LIMIT = 1200  # words
Event = Callable[[float, str], None]


class CharacterUpdate(BaseModel):
    """What changed for one character in this chapter."""
    name: Str
    location: Str = ""
    physical_status: Str = ""
    items_gained: StrList = []
    items_lost: StrList = []
    system_upgrades: StrList = []
    allegiances: StrList = []


class MemoryUpdate(BaseModel):
    """Facts later chapters must remember."""
    summary: Str
    character_updates: list[CharacterUpdate] = []
    new_hooks: StrList = []
    resolved_hooks: StrList = []


# --- Helpers --------------------------------------------------------------------------------
def clean_draft(text: str) -> str:
    """Remove headings, fences and chatty wrappers a model may put around prose."""
    text = re.sub(r"^```\w*\s*|\s*```$", "", text.strip())
    lines = text.split("\n")
    while lines and (
        not lines[0].strip()
        or re.match(r"^\s*(?:#{1,6}\s|\**\s*chapter\s+\w+\b.{0,80}$|\**(?:part|scene)\s+\w+\W*$)", lines[0], re.I)
        or re.match(r"^(?:here(?:'s| is)|sure|certainly|below is)\b.{0,120}:\s*$", lines[0], re.I)
    ):
        lines.pop(0)
    text = "\n".join(lines)
    text = re.sub(r"\n+\s*[(\[*]*(?:end of chapter|to be continued|word count|the end of part)\b[^\n]*\s*\Z", "", text, flags=re.I)
    return text.strip()


def style_block(state: NovelState) -> str:
    g = state.outline.prose_style_guide
    exemplars = "\n\n".join(f"<example>\n{e}\n</example>" for e in g.exemplars)
    return (f"Tone: {g.tone}\nPacing: {g.pacing}\nVocabulary: {g.vocabulary}\nPoint of view: {g.point_of_view}\n"
            f"Imitate the style of these examples, never their content:\n{exemplars}")


def states_block(state: NovelState, names: list[str]) -> str:
    lines = []
    for n in names:
        s = state.character_states.get(n)
        if not s:
            lines.append(f"- {n}: first appearance")
            continue
        lines.append(f"- {n}: at {s.location}; {s.physical_status}; carries/stores: {', '.join(s.inventory) or 'nothing noted'}; "
                     f"system/power level: {'; '.join(s.system_upgrades[-6:]) or 'base'}; "
                     f"allegiances: {', '.join(s.allegiances) or 'none noted'}; last seen ch{s.last_seen_chapter}")
    return "\n".join(lines)


def merge_character_state(old: CharacterState | None, up: CharacterUpdate, chapter: int) -> CharacterState:
    """Apply changes only; anything not mentioned is preserved."""
    s = old.model_copy(deep=True) if old else CharacterState()
    s.location = up.location or s.location
    s.physical_status = up.physical_status or s.physical_status
    lost = {norm(x) for x in up.items_lost}
    s.inventory = [i for i in s.inventory if norm(i) not in lost]
    s.inventory += [i for i in up.items_gained if norm(i) not in {norm(x) for x in s.inventory} | lost]
    s.system_upgrades += [u for u in up.system_upgrades if norm(u) not in {norm(x) for x in s.system_upgrades}]
    s.system_upgrades = s.system_upgrades[-15:]
    s.allegiances = up.allegiances or s.allegiances
    s.last_seen_chapter = chapter
    return s


def bound_summary(summary: str) -> str:
    """Keep the rolling summary under the limit, compressing old events hardest."""
    if word_count(summary) <= SUMMARY_LIMIT:
        return summary
    try:
        short = generate_text(
            "You compress story summaries without losing continuity.",
            f"{summary}\n\nRewrite this as a summary of at most 850 words. Compress early chapters most. Keep every "
            "death, betrayal, alliance, major item, power gained and unresolved question. Keep 'Ch N:' markers.", 0.2)
        if 150 < word_count(short) <= SUMMARY_LIMIT:
            return short
    except LLMOutputError:
        pass
    words = summary.split()  # last resort: keep the origin and the recent past
    return " ".join(words[:300]) + "\n[...]\n" + " ".join(words[-(SUMMARY_LIMIT - 310):])


def automatic_checks(state: NovelState) -> list[str]:
    """Problems code can detect more reliably than a model."""
    b, text = state.beat, state.current_chapter_draft
    issues = []
    words = word_count(text)
    if words < MIN_WORDS * 0.85:
        issues.append(f"The chapter is only {words} words. Expand it to at least {MIN_WORDS} with fuller scenes and dialogue.")
    hay = f" {norm(text)} "
    for name in b.characters_present:
        c = state.outline.character(name)
        # A first name or alias is enough; a full name rarely appears in good prose.
        keys = [w for w in norm(name).split() if len(w) > 2] + [norm(a) for a in (c.aliases if c else [])]
        first_person = name == state.outline.mc_name and "first" in state.outline.prose_style_guide.point_of_view.lower()
        if keys and not first_person and not any(f" {k} " in hay for k in keys):
            issues.append(f"{name} is planned for this chapter but never appears. Give them a real role.")
    for p in state.outline.grafted_powers:
        unlimited = re.search(r"unlimited|infinite|limitless|endless|no limit", " ".join(p.user_overrides), re.I)
        # Another character from the source book may rightly show a limited counter, so skip those scenes.
        rival = any(c and c.source_book_id == p.source_book_id and c.name != p.bound_to
                    for c in map(state.outline.character, b.characters_present))
        hit = re.search(r"\b(?:slots?|storage|capacity)\W{0,4}\d+\s*(?:/|of|out of)\s*\d+", text, re.I)
        if unlimited and hit and not rival and p.bound_to in b.characters_present:
            issues.append(f"'{hit.group(0)}' shows a storage maximum, but {p.bound_to}'s storage is unlimited. "
                          "Show only the number stored, with no maximum.")
    paras = [norm(p) for p in text.split("\n\n") if len(p) > 80]
    if len(paras) - len(set(paras)) > 0:
        issues.append("Whole paragraphs are repeated. Remove the repetition.")
    return issues


# --- Graph ----------------------------------------------------------------------------------
def build_engine(retriever: HybridRetriever, store: ProjectStore, on_event: Event, should_stop: Callable[[], bool]):
    def report(state: NovelState, step: float, message: str) -> None:
        n = state.outline.target_chapters
        on_event((state.current_chapter - 1 + step) / n, f"Chapter {state.current_chapter}/{n}: {message}")

    def powers_here(state: NovelState):
        return [p for p in state.outline.grafted_powers if p.bound_to in state.beat.characters_present]

    def retrieve_context(state: NovelState) -> dict:
        report(state, 0.02, "gathering lore")
        o, b = state.outline, state.beat
        cast = [c for n in b.characters_present if (c := o.character(n))]
        beats = " ".join(b.scene_beats)[:600]
        parts: list[str] = []

        lore = retriever.search([f"{o.setting[:150]} {beats}", b.purpose], [o.main_book_id], top_k=3, candidates=10)
        if lore:
            parts.append("WORLD LORE:\n" + "\n\n".join(fit_tokens(p.text, 350) for p in lore))
        by_book: dict[str, list[str]] = {}
        for c in cast:
            if c.source_book_id:
                by_book.setdefault(c.source_book_id, []).append(c.name)
        for book_id, names in by_book.items():
            hits = retriever.search([f"{', '.join(names)} speaking, dialogue and behaviour"], [book_id], top_k=2, candidates=8)
            if hits:
                parts.append(f"HOW {', '.join(names).upper()} TALK AND ACT:\n" + "\n\n".join(fit_tokens(p.text, 350) for p in hits))
            facts = retriever.graph_facts(" ".join(names), [book_id], 8)
            if facts:
                parts.append("RELATIONSHIPS: " + "; ".join(f"{f.source} {f.relation} {f.target}" for f in facts))
        for p in powers_here(state):
            if p.source_book_id:
                hits = retriever.search([f"{p.name} {b.power_beat}"], [p.source_book_id], top_k=2, candidates=8)
                if hits:
                    parts.append(f"{p.name.upper()} IN ITS SOURCE:\n" + "\n\n".join(fit_tokens(h.text, 350) for h in hits))
        return {"retrieved_context": fit_tokens("\n\n".join(parts), int(get_settings().prompt_budget() * 0.3)),
                "current_chapter_draft": "", "revision_count": 0, "critique": None, "reviewed": True, "best_draft": "",
                "best_score": -1.0, "best_notes": []}

    def system_prompt(state: NovelState) -> str:
        return (
            "You are a bestselling novelist writing one chapter of an original crossover novel. Write only the story: no "
            "headings, notes or commentary. Show rather than tell, use natural dialogue, and never summarise a scene you "
            "can dramatise. Do not copy sentences from reference material.\n\n"
            f"TRAJECTORY: {TRAJECTORY_GUIDE[state.outline.trajectory]}\n\nPROSE STYLE\n{style_block(state)}"
        )

    def chapter_brief(state: NovelState) -> str:
        o, b = state.outline, state.beat
        cast = [c for n in b.characters_present if (c := o.character(n))]
        collisions = [
            f"{e.character_a} x {e.character_b}: {e.nature}. {e.friction} -> {e.evolution}"
            + (" (THEY MEET NOW)" if e.first_meeting_chapter == b.chapter_num else "")
            + (" (PAYOFF NOW)" if e.payoff_chapter == b.chapter_num else "")
            for e in o.collision_matrix if e.character_a in b.characters_present and e.character_b in b.characters_present
        ]
        remaining = o.target_chapters - b.chapter_num
        if remaining == 0:
            pace = (f"THIS IS THE FINAL CHAPTER. Resolve the central conflict and every open thread. End conclusively, "
                    f"with no cliffhanger. Planned ending: {o.ending}")
        elif remaining <= 3:
            pace = f"{remaining} chapter(s) remain. Start no new subplots; drive toward: {o.ending}"
        else:
            pace = f"{remaining} chapters remain. Advance the plot without resolving the central conflict early."
        powers = powers_here(state)
        return (
            f"NOVEL: {o.title}\nPremise: {o.premise}\nCentral conflict: {o.central_conflict}\nProtagonist arc: {o.mc_arc}\n\n"
            f"WORLD RULES (never break):\n{bullets(o.world_rules)}\n\n"
            f"GRAFTED POWERS IN THIS CHAPTER:\n{bullets([p.render() for p in powers])}\n\n{ownership(powers)}"
            f"CHARACTERS PRESENT:\n{bullets([render_character(c, quotes=True) for c in cast])}\n\n"
            f"THEIR CURRENT STATE:\n{states_block(state, b.characters_present)}\n\n"
            f"RELATIONSHIPS IN PLAY:\n{bullets(collisions)}\n\nSTANDING INSTRUCTIONS:\n{bullets(o.standing_directives)}\n\n"
            f"REFERENCE MATERIAL (facts and voice only):\n{state.retrieved_context or '(none)'}\n\n"
            f"STORY SO FAR:\n{state.rolling_summary or '(this is the first chapter)'}\n\n"
            f"OPEN HOOKS:\n{bullets(state.active_hooks)}\n\n"
            f"HOW THE LAST CHAPTER ENDED:\n{state.previous_ending or '(none)'}\n\n"
            f"THIS CHAPTER: {b.chapter_num} of {o.target_chapters}, '{b.title}' (Act {b.act}, {b.phase}, tension {b.tension}/10)\n"
            f"Purpose: {b.purpose}\n"
            + (f"Power beat: {b.power_beat}\n" if b.power_beat else "")
            + f"Pacing: {pace}"
        )

    def draft_chapter(state: NovelState) -> dict:
        b = state.beat
        if state.critique is None:
            # Two halves: local models hold quality and length far better at ~1,000 words each.
            beats = b.scene_beats or [b.purpose]
            mid = max(1, (len(beats) + 1) // 2)
            first, second = beats[:mid], beats[mid:]
            brief = chapter_brief(state)
            report(state, 0.1, "drafting the first half")
            one = clean_draft(generate_text(
                system_prompt(state),
                f"{brief}\n\nWrite the FIRST HALF of the chapter, 900-1,200 words, covering only:\n{bullets(first)}\n\n"
                "Stop mid-chapter at a natural transition. Do not conclude.", 0.8))
            report(state, 0.35, "drafting the second half")
            closing = "End the novel." if b.chapter_num == state.outline.target_chapters else (
                f"End on this hook: {b.ending_hook}" if b.ending_hook else "End with forward momentum.")
            two = clean_draft(generate_text(
                system_prompt(state),
                f"{brief}\n\nFIRST HALF, already written:\n{one}\n\nContinue seamlessly from its last sentence. Write the "
                f"SECOND HALF, 900-1,200 words, covering:\n{bullets(second or ['the consequences and turning point of the scenes above'])}\n\n"
                f"Do not repeat anything already written. {closing}", 0.8))
            return {"current_chapter_draft": f"{one}\n\n{two}"}

        rev = state.revision_count + 1
        why = f"scored {state.critique.score}/10" if state.reviewed else "failed code checks, not reviewed"
        report(state, 0.65, f"revision {rev} ({why})")
        old = state.current_chapter_draft
        new = clean_draft(generate_text(
            system_prompt(state),
            f"{chapter_brief(state)}\n\nCURRENT DRAFT:\n{old}\n\nEDITOR'S NOTES:\n{bullets(state.critique.revision_notes)}\n\n"
            f"Rewrite the complete chapter, fixing every note and keeping what works. Length {MIN_WORDS}-{MAX_WORDS} words. "
            "Output only the chapter.", 0.7))
        # A "revision" that lost much of the chapter is truncated or summarised: keep the original.
        if word_count(new) < min(MIN_WORDS * 0.85, word_count(old) * 0.8):
            new = old
        return {"current_chapter_draft": new, "revision_count": rev}

    def voice_and_lore_critic(state: NovelState) -> dict:
        report(state, 0.6 if state.revision_count == 0 else 0.8, "checking lore, voice and pacing")
        o, b = state.outline, state.beat
        cast = [c for n in b.characters_present if (c := o.character(n))]
        remaining = o.target_chapters - b.chapter_num
        issues = automatic_checks(state)
        reviewed = True
        try:
            crit = generate_structured(
                Critique,
                "You are a demanding fiction editor. 8 means publishable, 5 means clear problems. Be specific.",
                f"WORLD RULES:\n{bullets(o.world_rules)}\n\nGRAFTED POWERS:\n{bullets([p.render() for p in powers_here(state)])}\n\n"
                f"CHARACTERS:\n{bullets([render_character(c, quotes=True) for c in cast])}\n\n"
                f"STATE BEFORE THIS CHAPTER:\n{states_block(state, b.characters_present)}\n\n"
                f"STORY SO FAR:\n{state.rolling_summary or '(first chapter)'}\n\n"
                f"PLAN: chapter {b.chapter_num} of {o.target_chapters} ({remaining} left), Act {b.act}, {b.phase}, tension "
                f"{b.tension}/10\nPurpose: {b.purpose}\nBeats:\n{bullets(b.scene_beats)}\nPower beat: {b.power_beat or 'none'}\n"
                f"Trajectory: {TRAJECTORY_GUIDE[o.trajectory]}\n\n<draft>\n{state.current_chapter_draft}\n</draft>\n\n"
                "The PLAN is approved canon: its events, status changes and outcomes are deliberate exceptions where they "
                "bend a rule. Never mark them down or ask to change them. Judge how well the draft carries out the plan, and "
                "flag only contradictions the plan does not call for. Every note must be fixable by rewriting this chapter.\n\n"
                "Score 0-10:\n- lore_score: obeys world rules, grafted power mechanics and established facts\n"
                "- voice_score: each character sounds like themselves; prose fits the trajectory\n"
                "- pacing_score: covers the beats, fits its act, and "
                + ("fully concludes the novel\n" if remaining == 0 else f"suits a story with {remaining} chapters left\n")
                + "Then list up to 5 revision_notes: quote the problem and say how to fix it.",
                temperature=0.1, max_tokens=4096,
            )
        except LLMOutputError:
            # An unreadable review should not discard a finished chapter, but must not count as a pass either.
            # The zeros are never shown or compared; code checks still apply.
            crit, reviewed = Critique(lore_score=0, voice_score=0, pacing_score=0), False
        if issues:
            crit.pacing_score = min(crit.pacing_score, 5.0)
            crit.revision_notes = [*issues, *crit.revision_notes]
        out: dict = {"critique": crit, "reviewed": reviewed}
        if not reviewed:
            # Never replace a draft that has a real score; between unreviewed drafts, keep the one with fewer issues.
            if state.best_score < 0 and (not state.best_draft or len(issues) <= len(state.best_notes)):
                out |= {"best_draft": state.current_chapter_draft, "best_notes": issues}
        elif crit.score > state.best_score:
            out |= {"best_draft": state.current_chapter_draft, "best_score": crit.score,
                    "best_notes": crit.revision_notes if crit.score < PASS_SCORE else []}
        return out

    def route_critique(state: NovelState) -> str:
        needs_work = state.critique.score < PASS_SCORE and state.critique.revision_notes
        return "draft_chapter" if needs_work and state.revision_count < MAX_REVISIONS else "update_memory"

    def update_memory(state: NovelState) -> dict:
        report(state, 0.9, "updating story memory")
        b, n = state.beat, state.current_chapter
        text = state.best_draft or state.current_chapter_draft  # revisions sometimes make things worse
        cast = state.outline.cast
        try:
            up = generate_structured(
                MemoryUpdate, "You maintain the continuity record of a novel. Record only what happens in the chapter.",
                f"STATE BEFORE:\n{states_block(state, b.characters_present)}\n\nOPEN HOOKS:\n{bullets(state.active_hooks)}\n\n"
                f"<chapter>\n{text}\n</chapter>\n\nWrite:\n- summary: at most 150 words, covering plot milestones\n"
                "- character_updates: for each character who appears: location, physical_status, items_gained, items_lost, "
                "system_upgrades (power levels or system changes), allegiances\n- new_hooks: questions left open\n"
                "- resolved_hooks: open hooks closed here, copied exactly from the list",
                temperature=0.1, max_tokens=4096,
            )
        except LLMOutputError:
            up = MemoryUpdate(summary=generate_text("You summarise fiction.", f"{text}\n\nSummarise in 150 words.", 0.2))
        summary = " ".join(up.summary.split()[:180])
        states = dict(state.character_states)
        for c in up.character_updates:
            if name := match_name(c.name, cast):
                states[name] = merge_character_state(states.get(name), c, n)
        resolved = {norm(h) for h in up.resolved_hooks}
        hooks = [h for h in state.active_hooks if norm(h) not in resolved]
        hooks += [h for h in up.new_hooks[:4] if norm(h) not in {norm(x) for x in hooks}]
        score = state.best_score if state.best_score >= 0 else None
        changes = {
            "rolling_summary": bound_summary(f"{state.rolling_summary}\nCh {n}: {summary}".strip()),
            "active_hooks": hooks[-12:], "character_states": states,
            "previous_ending": " ".join(text.split()[-180:]),
            "chapter_scores": {**state.chapter_scores, n: score},
            "chapter_notes": {**state.chapter_notes, n: state.best_notes}, "best_notes": [],
            "current_chapter": n + 1, "retrieved_context": "", "current_chapter_draft": "", "best_draft": "",
            "best_score": -1.0, "critique": None, "reviewed": True, "revision_count": 0,
        }
        store.checkpoint(state.model_copy(update=changes), n, b.title, text)
        on_event(n / state.outline.target_chapters, f"Chapter {n} saved ({'not reviewed' if score is None else f'score {score}/10'})")
        # Pausing here means a pause never loses work.
        return {**changes, "paused": should_stop()}

    g = StateGraph(NovelState)
    for fn in (retrieve_context, draft_chapter, voice_and_lore_critic, update_memory):
        g.add_node(fn.__name__, fn)
    g.add_edge(START, "retrieve_context")
    g.add_edge("retrieve_context", "draft_chapter")
    g.add_edge("draft_chapter", "voice_and_lore_critic")
    g.add_conditional_edges("voice_and_lore_critic", route_critique, ["draft_chapter", "update_memory"])
    g.add_conditional_edges("update_memory", lambda s: END if s.finished or s.paused else "retrieve_context",
                            [END, "retrieve_context"])
    return g.compile()


def generate_novel(
    pid: str, store: ProjectStore, retriever: HybridRetriever, on_event: Event,
    should_stop: Callable[[], bool] = lambda: False,
) -> NovelState:
    """Generate, or resume from the last saved chapter, until finished or paused."""
    state = store.load_state(pid)
    state.paused = False
    if state.finished:
        return state
    # At most 8 node visits per chapter: 1 retrieve + 3 drafts + 3 critiques + 1 memory.
    limit = 8 * (state.outline.target_chapters - state.current_chapter + 1) + 10
    result = build_engine(retriever, store, on_event, should_stop).invoke(state, {"recursion_limit": limit})
    return NovelState.model_validate(result)
