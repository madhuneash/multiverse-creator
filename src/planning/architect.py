"""Multiverse Architect: a LangGraph pipeline from a PlanRequest to a MasterOutline.

interpret_directive -> cast_and_bind -> compress_arc -> write_spine -> collide -> write_beats (loops)
"""
from __future__ import annotations

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from src.llm import LLMOutputError, generate_structured
from src.models import (
    ChapterBeat, ChapterSlot, CharacterProfile, CollisionEntry, GraftedPower, MasterOutline, PacingPlan,
    PlanRequest, Str, StrList, StoryBible,
)
from src.planning.arc_compressor import compress_arc, density_for
from src.planning.directive import DirectiveItem, ground_power, parse_directive
from src.rag_agent.retrieval import HybridRetriever
from src.storage.library import Library
from src.utils import bullets, norm

Progress = Callable[[float, str], None]
BEAT_BATCH = 4

TRAJECTORY_GUIDE = {
    "positive_heroic": (
        "POSITIVE / HEROIC. Hardship is real but choices rooted in courage, loyalty and growth pay off. "
        "The protagonist becomes better and stronger. The ending is earned, hopeful and complete."
    ),
    "dark_antiheroic": (
        "DARK / ANTI-HEROIC. Power costs something human. The protagonist compromises, wins by ruthless means and "
        "is changed for the worse. The ending is complete but morally heavy: tragic, pyrrhic or chillingly triumphant."
    ),
}
SYSTEM = (
    "You are a master novelist planning an original crossover novel. Be concrete: name people, places, choices and "
    "consequences. Create new events; never retell the source books' plots."
)


class _Spine(BaseModel):
    """The overall story."""
    title: Str
    premise: Str
    central_conflict: Str
    mc_arc: Str
    ending: Str
    subplots: StrList


class _Collisions(BaseModel):
    """Character collision matrix."""
    entries: list[CollisionEntry]


class _Beats(BaseModel):
    """Beat sheet for a run of chapters."""
    chapters: list[ChapterBeat]


class PlanState(BaseModel):
    request: PlanRequest
    main: StoryBible
    guests: list[StoryBible]
    items: list[DirectiveItem] = []
    mc_name: str = ""
    cast: list[CharacterProfile] = []
    arrivals: list[str] = []
    powers: list[GraftedPower] = []
    directives: list[str] = []
    world_rules: list[str] = []
    pacing: PacingPlan | None = None
    spine: _Spine | None = None
    collisions: list[CollisionEntry] = []
    beats: list[ChapterBeat] = []
    warnings: list[str] = []


def find_protagonist(bible: StoryBible) -> CharacterProfile:
    if not bible.major_characters:
        raise ValueError(f"'{bible.book_title}' has no extracted characters. Rebuild its Story Bible first.")
    def is_lead(c: CharacterProfile) -> bool:
        role = c.role.lower()
        return "protagonist" in role or "main character" in role
    return next((c for c in bible.major_characters if is_lead(c)), bible.major_characters[0])


def match_name(name: str, cast: list[CharacterProfile]) -> str | None:
    """Resolve a loosely written name to a cast member."""
    key = norm(name)
    if not key:
        return None
    for c in cast:
        if key == norm(c.name) or key in {norm(a) for a in c.aliases}:
            return c.name
    hits = [c.name for c in cast if set(key.split()) <= set(norm(c.name).split())
            or set(norm(c.name).split()) <= set(key.split())]
    # "Kael" with both "Kael Dorn" and "Kael Dorn of Iron Tide" present means the plain one.
    base = [h for h in hits if all(set(norm(h).split()) <= set(norm(o).split()) for o in hits)]
    return base[0] if len(base) == 1 else None


def render_character(c: CharacterProfile, quotes: bool = False) -> str:
    origin = "original character by the user" if c.is_custom else f"from {c.source_book_title}"
    text = (f"{c.name} ({origin}): {c.role}. Wants: {c.core_motivation}. Abilities: {', '.join(c.abilities) or 'none'}. "
            f"Flaws: {', '.join(c.flaws) or 'none stated'}.")
    if c.background:
        text += f" Background: {c.background}"
    if quotes and c.signature_quotes:
        text += "\n  Speaks like: " + " / ".join(f'"{q}"' for q in c.signature_quotes)
    return text


def select_cast(req: PlanRequest, main: StoryBible, guests: list[StoryBible]) -> tuple[str, list[CharacterProfile], list[str]]:
    """Pick the cast. Returns (mc_name, cast, arrivals)."""
    _, _, main_n, guest_n = density_for(req.target_chapters)
    custom = req.active_custom_character
    cast: list[CharacterProfile] = []

    def add(c: CharacterProfile) -> CharacterProfile:
        c = c.model_copy(deep=True)
        if any(norm(x.name) == norm(c.name) for x in cast):
            c.name = f"{c.name} of {c.source_book_title or 'another world'}"
        cast.append(c)
        return c

    custom_is_mc = bool(custom and req.mc_name and norm(req.mc_name) == norm(custom.name))
    lead = next((c for c in main.major_characters if req.mc_name and norm(c.name) == norm(req.mc_name)), None)
    lead = lead or find_protagonist(main)
    mc = add(lead)
    for c in [c for c in main.major_characters if c.name != lead.name][: main_n - 1]:
        add(c)

    arrivals: list[str] = []
    wanted = {norm(n) for n in req.guest_character_names}
    ranked = [[c for c in g.major_characters if norm(c.name) in wanted] or g.major_characters[:guest_n] for g in guests]
    # Interleave books so each world's lead arrives before anyone's second.
    for i in range(max((len(r) for r in ranked), default=0)):
        arrivals += [add(r[i]).name for r in ranked if i < len(r)]
    if custom:
        c = add(CharacterProfile(
            name=custom.name, role="protagonist" if custom_is_mc else "major original character",
            core_motivation=custom.goal, abilities=[custom.powers] if custom.powers else [],
            background=" ".join(x for x in (custom.origin_backstory, f"Personality: {custom.personality}." if custom.personality else "") if x),
            is_custom=True,
        ))
        if custom_is_mc:
            mc = c
        else:
            arrivals.insert(0, c.name)
    return mc.name, cast, arrivals


def batch_size(done: int, total: int) -> int:
    """Chapters to plan next. Never leaves the final chapter alone, so climax and ending are planned together."""
    left = total - done
    return BEAT_BATCH - 1 if left == BEAT_BATCH + 1 else min(BEAT_BATCH, left)


def ownership(powers: list[GraftedPower]) -> str:
    """States who holds each grafted power, so a similar power elsewhere cannot absorb it."""
    if not powers:
        return ""
    lines = [
        f"{p.bound_to} personally has and uses their own {p.name} ({'; '.join(p.user_overrides) or 'as in its source'}). "
        f"If another character has a similar power, it is a separate one with its own rules; "
        f"{p.bound_to} never needs to borrow it." for p in powers
    ]
    return f"WHO HOLDS THE GRAFTED POWERS:\n{bullets(lines)}\n\n"


def fallback_beat(slot: ChapterSlot, mc: str, ending: str) -> ChapterBeat:
    """Usable beat for a chapter the model failed to plan. The user can edit it."""
    beats = [f"{mc} faces the next step of the central conflict ({slot.phase.lower()})."]
    beats += [f"{n} enters the story and collides with {mc}." for n in slot.introduces]
    if slot.phase.startswith(("Resolution", "Climax and")):
        beats.append(f"The story closes: {ending}")
    return ChapterBeat(chapter_num=slot.chapter_num, title=slot.phase.split(":")[0], purpose=slot.phase,
                       scene_beats=beats, characters_present=[mc, *slot.introduces])


def normalise_beat(b: ChapterBeat, slot: ChapterSlot, state: PlanState) -> ChapterBeat:
    """Force the computed slot values and valid cast names onto a model-written beat."""
    present = list(dict.fromkeys(n for x in b.characters_present if (n := match_name(x, state.cast))))
    present += [n for n in slot.introduces if n not in present]
    b.characters_present = present or [state.mc_name]
    b.chapter_num, b.act, b.phase, b.tension = slot.chapter_num, slot.act, slot.phase, slot.tension
    b.title = b.title or slot.phase.split(":")[0]
    if state.powers:
        names = ", ".join(p.name for p in state.powers)
        if slot.power_milestone and not b.power_beat:
            b.power_beat = f"{names}: growth milestone {slot.power_milestone} of {state.pacing.power_milestones}"
        elif not b.power_beat and any(p.bound_to in present for p in state.powers):
            b.power_beat = f"{names}: used in a practical way that affects the scene"
    if slot.chapter_num == state.request.target_chapters:
        b.ending_hook = ""
    return b


def build_planner(retriever: HybridRetriever, library: Library, progress: Progress):
    def interpret(state: PlanState) -> dict:
        progress(0.02, "Interpreting your directive")
        return {"items": parse_directive(state.request.custom_directive, library.list_books())}

    def cast_and_bind(state: PlanState) -> dict:
        progress(0.08, "Choosing the cast and binding powers")
        mc, cast, arrivals = select_cast(state.request, state.main, state.guests)
        rules = list(state.main.world_rules)
        powers, directives, warnings = [], [], []
        for item in state.items:
            if item.kind != "power_graft":
                directives.append(item.instruction)
                continue
            target = match_name(item.target_character, cast) or mc
            power, warning = ground_power(
                item, state.request.custom_directive, library.list_books(), retriever, library, target)
            powers.append(power)
            if warning:
                warnings.append(warning)
            holder = next(c for c in cast if c.name == target)
            holder.abilities.insert(0, f"{power.name} ({'; '.join(power.user_overrides) or 'grafted power'})")
            rules.append("GRAFTED SYSTEM: " + power.render().replace("\n  ", ". "))
        return {"mc_name": mc, "cast": cast, "arrivals": arrivals, "powers": powers,
                "directives": directives, "world_rules": rules, "warnings": warnings}

    def pace(state: PlanState) -> dict:
        return {"pacing": compress_arc(state.request.target_chapters, state.main.core_themes,
                                       state.arrivals, bool(state.powers))}

    def brief(state: PlanState) -> str:
        p = state.pacing
        return (
            f"MAIN WORLD: {state.main.book_title}\nSetting: {state.main.setting}\n"
            f"Themes: {', '.join(state.main.core_themes)}\nWorld rules:\n{bullets(state.world_rules)}\n\n"
            f"TRAJECTORY: {TRAJECTORY_GUIDE[state.request.trajectory]}\n\nPROTAGONIST: {state.mc_name}\n"
            f"CAST:\n{bullets([render_character(c) for c in state.cast])}\n\n"
            f"{ownership(state.powers)}"
            f"AUTHOR'S STANDING INSTRUCTIONS:\n{bullets(state.directives)}\n\n"
            f"LENGTH: exactly {p.target_chapters} chapters ({p.act_lengths[0]} / {p.act_lengths[1]} / "
            f"{p.act_lengths[2]} per act), {p.density} density, at most {p.max_subplots} subplot(s)."
        )

    def write_spine(state: PlanState) -> dict:
        progress(0.2, "Designing the story spine")
        spine = generate_structured(
            _Spine, SYSTEM,
            brief(state) + "\n\nDesign the novel. Explain in the premise how the guest characters come to be in the main "
            "world. Write: title, premise (one paragraph), central_conflict, mc_arc (start -> change -> end), ending "
            "(exactly how everything resolves), subplots (within the limit).",
            temperature=0.8,
        )
        spine.subplots = spine.subplots[: state.pacing.max_subplots]
        return {"spine": spine}

    def collide(state: PlanState) -> dict:
        progress(0.3, "Building the character collision matrix")
        n = state.request.target_chapters
        entries: list[CollisionEntry] = []
        if state.arrivals:
            arrive = {x: s.chapter_num for s in state.pacing.slots for x in s.introduces}
            schedule = "\n".join(f"- {name} arrives in chapter {ch}" for name, ch in arrive.items())
            try:
                raw = generate_structured(
                    _Collisions, SYSTEM,
                    f"{brief(state)}\n\nPremise: {state.spine.premise}\nArrivals:\n{schedule}\n\n"
                    f"Build the collision matrix. For each arriving character write one entry with {state.mc_name}, plus "
                    "the most explosive pairings between other characters from different worlds. Say how their values, "
                    "methods and powers clash, how the relationship evolves, and the chapter where it pays off. Write at most "
                    f"{len(state.arrivals) + 3} entries, and keep each text field under 25 words.",
                    temperature=0.7, max_tokens=4096,
                ).entries
            except LLMOutputError:
                raw = []
            seen: set[frozenset[str]] = set()
            for e in raw:
                a, b = match_name(e.character_a, state.cast), match_name(e.character_b, state.cast)
                if not a or not b or a == b or frozenset((a, b)) in seen:
                    continue
                seen.add(frozenset((a, b)))
                e.character_a, e.character_b = a, b
                # Nobody can meet before both have arrived.
                e.first_meeting_chapter = min(n, max(e.first_meeting_chapter, arrive.get(a, 1), arrive.get(b, 1)))
                e.payoff_chapter = min(n, max(e.payoff_chapter or n - 1, e.first_meeting_chapter))
                entries.append(e)
            for name in state.arrivals:
                if frozenset((name, state.mc_name)) not in seen:
                    entries.append(CollisionEntry(
                        character_a=state.mc_name, character_b=name, first_meeting_chapter=arrive[name],
                        nature="uneasy ally", friction="Conflicting loyalties and methods from different worlds",
                        evolution="Tested by the central conflict", payoff_chapter=max(arrive[name], n - 1)))
        return {"collisions": entries}

    def write_beats(state: PlanState) -> dict:
        n, done = state.request.target_chapters, len(state.beats)
        slots = state.pacing.slots[done : done + batch_size(done, n)]
        progress(0.35 + 0.65 * done / n, f"Plotting chapters {slots[0].chapter_num}-{slots[-1].chapter_num} of {n}")
        lines = []
        for s in slots:
            line = f"Chapter {s.chapter_num} | Act {s.act} | {s.phase} | tension {s.tension}/10 | theme: {s.theme}"
            if s.introduces:
                line += f" | INTRODUCE: {', '.join(s.introduces)}"
            if s.power_milestone:
                line += f" | POWER MILESTONE {s.power_milestone}/{state.pacing.power_milestones}"
            if s.chapter_num == n:
                line += (" | FINAL CHAPTER: resolve everything, no cliffhanger. The climax is already over: show its "
                         "consequences and the characters' new lives, and never replay it")
            elif s.phase.startswith("Climax"):
                line += " | The confrontation is fully decided here. Leave its aftermath and farewells for later chapters"
            lines.append(line)
        previous = "\n".join(f"Ch{b.chapter_num} {b.title}: {b.purpose} Hook: {b.ending_hook}" for b in state.beats)
        if state.beats:  # full detail of the latest chapter, so the next one continues instead of repeating
            previous += f"\n\nWhat happens in chapter {done}, in full:\n{bullets(state.beats[-1].scene_beats)}"
        last = slots[-1].chapter_num
        collisions = [f"{c.character_a} x {c.character_b} (meet ch{c.first_meeting_chapter}, payoff ch{c.payoff_chapter}): "
                      f"{c.nature}. {c.friction} -> {c.evolution}"
                      for c in state.collisions if c.first_meeting_chapter <= last]
        unseen = {x for s in state.pacing.slots[done + len(slots):] for x in s.introduces}
        got: dict[int, ChapterBeat] = {}
        warnings = list(state.warnings)
        try:
            result = generate_structured(
                _Beats, SYSTEM,
                f"{brief(state)}\n\nPremise: {state.spine.premise}\nConflict: {state.spine.central_conflict}\n"
                f"Arc: {state.spine.mc_arc}\nSubplots:\n{bullets(state.spine.subplots)}\nPlanned ending: "
                f"{state.spine.ending}\n\nCollisions in play:\n{bullets(collisions)}\n\nGrafted powers:\n"
                f"{bullets([p.render() for p in state.powers])}\n\nChapters planned so far:\n{previous or '(none)'}\n\n"
                f"Plan EXACTLY these {len(slots)} chapters, following each fixed slot:\n" + "\n".join(lines) + "\n\nEvery event happens once. Do not repeat or re-stage a scene from an earlier chapter. Every beat must be possible "
                "under the world rules and power limits above; never plan an event that breaks one.\n"
                + (f"Not yet arrived, so do not use: {', '.join(sorted(unseen))}.\n" if unseen else "")
                + "For each: chapter_num, title, purpose (one sentence), scene_beats (3-5 concrete scenes with cause and "
                "effect), characters_present (cast names only), power_beat (how the holder of a grafted power personally uses "
                "or grows it in this chapter; blank if no powers), ending_hook.",
                temperature=0.7,
            )
            numbers = [b.chapter_num for b in result.chapters]
            if set(numbers) & {s.chapter_num for s in slots}:
                got = {b.chapter_num: b for b in result.chapters}
            else:  # numbered 1..k instead of the real chapter numbers
                got = {s.chapter_num: b for s, b in zip(slots, result.chapters)}
        except LLMOutputError:
            pass
        beats = list(state.beats)
        for s in slots:
            b = got.get(s.chapter_num)
            if b is None or not b.scene_beats:
                warnings.append(f"Chapter {s.chapter_num} got a placeholder plan. Edit its beats before generating.")
                b = fallback_beat(s, state.mc_name, state.spine.ending)
            b.characters_present = [c for c in b.characters_present if match_name(c, state.cast) not in unseen]
            beats.append(normalise_beat(b, s, state))
        return {"beats": beats, "warnings": warnings}

    g = StateGraph(PlanState)
    steps = [("interpret_directive", interpret), ("cast_and_bind", cast_and_bind), ("compress_arc", pace),
             ("write_spine", write_spine), ("collide", collide), ("write_beats", write_beats)]
    prev = START
    for name, fn in steps:
        g.add_node(name, fn)
        g.add_edge(prev, name)
        prev = name
    g.add_conditional_edges("write_beats",
                            lambda s: END if len(s.beats) >= s.request.target_chapters else "write_beats",
                            [END, "write_beats"])
    return g.compile()


def create_outline(req: PlanRequest, retriever: HybridRetriever, library: Library, progress: Progress) -> MasterOutline:
    """Produce a complete MasterOutline with exactly req.target_chapters beats."""
    main = library.bible(req.main_book_id)
    if main is None:
        raise ValueError("The Main Book has no Story Bible yet.")
    guest_ids = [g for g in dict.fromkeys(req.guest_book_ids) if g != req.main_book_id]
    guests = [b for g in guest_ids if (b := library.bible(g))]
    result = build_planner(retriever, library, progress).invoke(
        PlanState(request=req, main=main, guests=guests), {"recursion_limit": 60})
    s = PlanState.model_validate(result)
    progress(1.0, "Master outline ready")
    return MasterOutline(
        title=s.spine.title or "Untitled", premise=s.spine.premise, trajectory=req.trajectory,
        target_chapters=req.target_chapters, main_book_id=main.book_id, main_book_title=main.book_title,
        guest_book_ids=[g.book_id for g in guests], mc_name=s.mc_name, mc_arc=s.spine.mc_arc,
        central_conflict=s.spine.central_conflict, ending=s.spine.ending, subplots=s.spine.subplots,
        setting=main.setting, core_themes=main.core_themes, world_rules=s.world_rules,
        prose_style_guide=main.prose_style_guide, cast=s.cast, grafted_powers=s.powers,
        standing_directives=s.directives, collision_matrix=s.collisions, pacing=s.pacing,
        chapter_beat_sheet=s.beats, warnings=s.warnings,
    )
