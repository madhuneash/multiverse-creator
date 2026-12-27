"""All Pydantic v2 models: library, extraction, planning and generation state."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field

Trajectory = Literal["positive_heroic", "dark_antiheroic"]


# --- Lenient field types: local models often return a string where a list is expected -------
def _to_str(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, dict):
        return ": ".join(str(x) for x in v.values() if x)
    if isinstance(v, list):
        return "; ".join(str(_to_str(x)) for x in v)
    return v if isinstance(v, str) else str(v)


def _to_str_list(v: Any) -> Any:
    if v is None or v == "":
        return []
    if isinstance(v, str):
        v = [p.strip(" -*•\t") for p in v.split("\n")]
    elif isinstance(v, dict):
        v = [f"{k}: {_to_str(x)}" for k, x in v.items()]
    if isinstance(v, list):
        return [s for s in (str(_to_str(x)).strip() for x in v) if s]
    return v


def _to_score(v: Any) -> Any:
    if isinstance(v, str):
        v = v.split("/")[0].strip()
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return max(0.0, min(10.0, f / 10 if f > 10 else f))


Str = Annotated[str, BeforeValidator(_to_str)]
StrList = Annotated[list[str], BeforeValidator(_to_str_list)]
Score = Annotated[float, BeforeValidator(_to_score)]


# --- Library --------------------------------------------------------------------------------
class Chapter(BaseModel):
    num: int
    title: str
    text: str


class Chunk(BaseModel):
    book_id: str
    book_title: str
    chapter_num: int
    chapter_title: str = ""
    chunk_index: int
    text: str


class BookMeta(BaseModel):
    book_id: str
    number: int  # stable "Book N" reference used by directives
    title: str
    source: str
    num_chapters: int = 0
    num_chunks: int = 0
    vectors_ready: bool = False
    bible_ready: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def label(self) -> str:
        return f"Book {self.number} · {self.title}"


# --- Map phase ------------------------------------------------------------------------------
class CharacterNote(BaseModel):
    """What one character does in this section."""
    name: Str
    actions: Str = ""
    abilities: StrList = []


class MechanicNote(BaseModel):
    """A magic, technology or system mechanic."""
    name: Str
    description: Str = ""


class DialogueQuote(BaseModel):
    """A line of dialogue copied exactly from the text."""
    speaker: Str
    quote: Str


class Relation(BaseModel):
    """A relationship between two named entities."""
    source: Str
    source_type: Str = Field("character", description="character, power, faction, location or item")
    relation: Str = Field(description="short verb phrase, e.g. 'wields', 'mentors', 'member of'")
    target: Str
    target_type: Str = "character"


class SceneNotes(BaseModel):
    """Structured notes for one section of a book."""
    summary: Str = Field(description="3-5 sentence summary")
    characters: list[CharacterNote] = []
    key_events: StrList = []
    mechanics: list[MechanicNote] = []
    themes: StrList = []
    dialogue_quotes: list[DialogueQuote] = []
    relations: list[Relation] = []


class SectionNotes(SceneNotes):
    chapter_num: int
    window: int


# --- Story bible ----------------------------------------------------------------------------
class CharacterProfile(BaseModel):
    name: Str
    role: Str = ""
    core_motivation: Str = ""
    abilities: StrList = []
    flaws: StrList = []
    signature_quotes: StrList = []
    aliases: StrList = []
    background: Str = ""
    source_book_id: str = ""
    source_book_title: str = ""
    is_custom: bool = False


class ProseStyleGuide(BaseModel):
    tone: Str = ""
    pacing: Str = ""
    vocabulary: Str = ""
    point_of_view: Str = ""
    exemplars: StrList = []


class StoryBible(BaseModel):
    book_id: str
    book_title: str
    synopsis: str = ""
    setting: str = ""
    core_themes: list[str] = []
    world_rules: list[str] = []
    prose_style_guide: ProseStyleGuide = ProseStyleGuide()
    major_characters: list[CharacterProfile] = []


# --- Retrieval / Q&A ------------------------------------------------------------------------
class Passage(BaseModel):
    text: str
    book_id: str
    book_title: str
    chapter_num: int
    chunk_index: int
    score: float = 0.0

    @property
    def citation(self) -> str:
        return f"[{self.book_title} - Chapter {self.chapter_num}]"


class GraphFact(BaseModel):
    source: str
    relation: str
    target: str
    book_id: str
    book_title: str
    chapters: list[int] = []

    def render(self) -> str:
        cites = ", ".join(f"[{self.book_title} - Chapter {c}]" for c in self.chapters[:3])
        return f"{self.source} -> {self.relation} -> {self.target} {cites}"


# --- Planning -------------------------------------------------------------------------------
class CustomCharacter(BaseModel):
    name: str = Field(min_length=1)
    origin_backstory: str = ""
    personality: str = ""
    powers: str = ""
    goal: str = ""


class GraftedPower(BaseModel):
    """A power or system bound permanently to a character."""
    name: str
    bound_to: str
    source_book_id: str = ""
    source_book_title: str = ""
    mechanics: list[str] = []
    limits: list[str] = []
    user_overrides: list[str] = []
    progression: list[str] = []
    citations: list[str] = []
    grounded: bool = False

    def render(self) -> str:
        origin = f" (origin: {self.source_book_title})" if self.source_book_title else ""
        return (
            f"{self.name}{origin}, permanently bound to {self.bound_to}\n"
            f"  User-specified rules (override everything else): {'; '.join(self.user_overrides) or 'none'}\n"
            f"  Mechanics: {'; '.join(self.mechanics) or 'as named'}\n"
            f"  Limits: {'; '.join(self.limits) or 'none stated'}\n"
            f"  Progression: {'; '.join(self.progression) or 'grows with use'}"
        )


class PlanRequest(BaseModel):
    main_book_id: str
    guest_book_ids: list[str] = []
    trajectory: Trajectory = "positive_heroic"
    target_chapters: int = Field(25, ge=5, le=60)
    custom_directive: str = ""
    custom_character_enabled: bool = False
    custom_character: CustomCharacter | None = None
    mc_name: str = ""  # blank = main book's protagonist
    guest_character_names: list[str] = []  # blank = most important, sized to length

    @property
    def active_custom_character(self) -> CustomCharacter | None:
        """The custom character, only when explicitly enabled AND provided."""
        return self.custom_character if self.custom_character_enabled else None


class ChapterSlot(BaseModel):
    """Mathematically fixed role of one chapter, before any prose planning."""
    chapter_num: int
    act: int
    phase: str
    tension: int
    theme: str = ""
    introduces: list[str] = []
    power_milestone: int = 0  # 1-based milestone index, 0 = none


class PacingPlan(BaseModel):
    target_chapters: int
    act_lengths: tuple[int, int, int]
    density: Literal["compressed", "standard", "expanded", "epic"]
    max_subplots: int
    power_milestones: int
    slots: list[ChapterSlot]


class CollisionEntry(BaseModel):
    """How two characters from different worlds affect each other."""
    character_a: Str
    character_b: Str
    first_meeting_chapter: int = 0
    nature: Str = Field("", description="ally, rival, mentor, enemy, foil...")
    friction: Str = ""
    evolution: Str = ""
    payoff_chapter: int = 0


class ChapterBeat(BaseModel):
    chapter_num: int
    act: int = 1
    title: Str = ""
    phase: Str = ""
    purpose: Str = ""
    scene_beats: StrList = []
    characters_present: StrList = []
    power_beat: Str = ""
    tension: int = 5
    ending_hook: Str = ""


class MasterOutline(BaseModel):
    title: str
    premise: str
    trajectory: Trajectory
    target_chapters: int
    main_book_id: str
    main_book_title: str
    guest_book_ids: list[str] = []
    mc_name: str
    mc_arc: str = ""
    central_conflict: str = ""
    ending: str = ""
    subplots: list[str] = []
    setting: str = ""
    core_themes: list[str] = []
    world_rules: list[str] = []
    prose_style_guide: ProseStyleGuide
    cast: list[CharacterProfile]
    grafted_powers: list[GraftedPower] = []
    standing_directives: list[str] = []
    collision_matrix: list[CollisionEntry] = []
    pacing: PacingPlan
    chapter_beat_sheet: list[ChapterBeat]
    warnings: list[str] = []

    def character(self, name: str) -> CharacterProfile | None:
        return next((c for c in self.cast if c.name.lower() == name.lower()), None)


# --- Generation -----------------------------------------------------------------------------
class CharacterState(BaseModel):
    location: str = "unknown"
    physical_status: str = "healthy"
    inventory: list[str] = []
    system_upgrades: list[str] = []
    allegiances: list[str] = []
    last_seen_chapter: int = 0


class Critique(BaseModel):
    """Editorial evaluation of a chapter draft. Scores are 0-10."""
    lore_score: Score
    voice_score: Score
    pacing_score: Score
    revision_notes: StrList = Field([], description="specific, actionable fixes")

    @property
    def score(self) -> float:
        dims = (self.lore_score, self.voice_score, self.pacing_score)
        mean = sum(dims) / 3
        # One badly failing dimension must not hide behind two good ones.
        return round(min(mean, 7.0) if min(dims) <= 5 else mean, 1)


class NovelState(BaseModel):
    """Everything carried between chapters. Prior chapter text is never included."""
    project_id: str
    outline: MasterOutline
    current_chapter: int = 1
    rolling_summary: str = ""
    active_hooks: list[str] = []
    character_states: dict[str, CharacterState] = {}
    previous_ending: str = ""
    retrieved_context: str = ""
    current_chapter_draft: str = ""
    revision_count: int = 0
    critique: Critique | None = None
    reviewed: bool = True  # False when the editor's reply for the current draft was unreadable
    best_draft: str = ""
    best_score: float = -1.0
    best_notes: list[str] = []
    chapter_scores: dict[int, float | None] = {}  # None: saved without an editor review
    chapter_notes: dict[int, list[str]] = {}  # editor notes left unresolved in saved chapters
    paused: bool = False

    @property
    def beat(self) -> ChapterBeat:
        return self.outline.chapter_beat_sheet[self.current_chapter - 1]

    @property
    def finished(self) -> bool:
        return self.current_chapter > self.outline.target_chapters
