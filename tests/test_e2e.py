"""Full workflow against the fake server with real Qdrant, NetworkX and LangGraph."""
import io
import zipfile

import pytest

from src.export.exporters import to_epub, to_markdown
from src.generation.engine import bound_summary, generate_novel
from src.ingestion.pipeline import ingest_pdf, process_book
from src.llm import LLMOutputError
from src.models import Critique, CustomCharacter, PlanRequest
from src.planning.architect import create_outline
from src.rag_agent.agent import NOT_FOUND, ask
from tests.conftest import make_pdf

quiet = lambda f, m: None  # noqa: E731


@pytest.fixture
def books(svc, tmp_path):
    a = ingest_pdf(make_pdf(tmp_path / "a.pdf", "The Lantern", "Kael Dorn"), "", svc.library, svc.store, quiet)
    b = ingest_pdf(make_pdf(tmp_path / "b.pdf", "Iron Tide", "Captain Rusk"), "", svc.library, svc.store, quiet)
    return a, b


def test_ingestion_outputs(svc, books, tmp_path):
    a, b = books
    assert (a.number, b.number) == (1, 2) and a.bible_ready and a.vectors_ready
    bible = svc.library.bible(a.book_id)
    source = "\n".join(c.text for c in svc.library.chapters(a.book_id))
    assert len(bible.prose_style_guide.exemplars) == 3 and all(e in source for e in bible.prose_style_guide.exemplars)
    kael = next(c for c in bible.major_characters if c.name == "Kael Dorn")
    assert kael.signature_quotes == ["The dashboard never lies to me, Mira."]
    assert not any(c.signature_quotes for c in bible.major_characters if c.name == "Mira")  # invented quote rejected
    g = svc.library.graph(a.book_id)
    assert g.has_edge("kael dorn", "status dashboard", key="wields")
    again = ingest_pdf(tmp_path / "a.pdf", "", svc.library, svc.store, quiet)
    assert again.book_id == a.book_id and len(svc.library.list_books()) == 2


def test_ingestion_resumes(svc, env, tmp_path):
    env.fail_after = 2
    with pytest.raises(Exception):
        ingest_pdf(make_pdf(tmp_path / "a.pdf", "The Lantern", "Kael"), "", svc.library, svc.store, quiet)
    meta = svc.library.list_books()[0]
    assert meta.vectors_ready and not meta.bible_ready
    kept = len(svc.library.notes(meta.book_id))
    assert kept >= 1
    env.fail_after = None
    env.calls.clear()
    assert process_book(meta, svc.library, svc.store, quiet).bible_ready
    assert env.names().count("SceneNotes") == len(svc.library.notes(meta.book_id)) - kept


def test_qa(svc, books):
    a, b = books
    r = ask(svc.retriever, "How does Kael use the dashboard?", [a.book_id])
    assert "[The Lantern - Chapter 1]" in r.answer and "99" not in r.answer and len(r.removed_citations) == 1
    assert {p.book_id for p in r.passages} == {a.book_id} and r.facts
    both = ask(svc.retriever, "Compare Kael and Rusk", [a.book_id, b.book_id])
    assert {p.book_id for p in both.passages} == {a.book_id, b.book_id}
    assert ask(svc.retriever, "anything", []).answer == NOT_FOUND


def plan(svc, books, n=5, **kw):
    a, b = books
    req = PlanRequest(main_book_id=b.book_id, guest_book_ids=[a.book_id], target_chapters=n,
                      custom_directive="From Book 1, add a magical system dashboard power to the MC with unlimited storage space", **kw)
    return create_outline(req, svc.retriever, svc.library, quiet)


@pytest.mark.parametrize("n", [5, 13, 40])
def test_outline(svc, env, books, n):
    o = plan(svc, books, n)
    assert [b.chapter_num for b in o.chapter_beat_sheet] == list(range(1, n + 1)) and not o.warnings
    p = o.grafted_powers[0]
    assert p.source_book_title == "The Lantern" and p.bound_to == o.mc_name and p.grounded and p.citations
    assert p.user_overrides == ["unlimited storage space"]
    assert p.limits == ["Withdrawals cost warmth"]  # source rules were reconciled with the override
    beats = next(c["prompt"] for c in env.calls if c["schema"] == "_Beats")
    assert f"{o.mc_name} personally has and uses their own Status Dashboard" in beats
    assert any("unlimited storage space" in r for r in o.world_rules)
    assert any("unlimited storage space" in x for x in o.character(o.mc_name).abilities)
    names = {c.name for c in o.cast}
    assert all(set(b.characters_present) <= names and b.characters_present for b in o.chapter_beat_sheet)
    assert o.collision_matrix and o.chapter_beat_sheet[-1].ending_hook == ""


def test_custom_character_only_when_enabled(svc, books):
    hero = CustomCharacter(name="Zed Quill", powers="ink magic")
    off = plan(svc, books, custom_character=hero, custom_character_enabled=False, mc_name="Zed Quill")
    assert "Zed" not in off.model_dump_json()
    on = plan(svc, books, custom_character=hero, custom_character_enabled=True)
    assert on.character("Zed Quill").is_custom
    assert any("Zed Quill" in b.characters_present for b in on.chapter_beat_sheet)
    lead = plan(svc, books, custom_character=hero, custom_character_enabled=True, mc_name="Zed Quill")
    assert lead.mc_name == "Zed Quill" and lead.grafted_powers[0].bound_to == "Zed Quill"


def test_generation_revision_pause_resume_rewind_export(svc, env, books):
    pid = svc.projects.create(plan(svc, books))
    env.calls.clear()
    env.scores = [4, 6, 5]  # chapter 1: draft 4, revision 6, revision 5 -> keep the 6
    stop = {"now": True}
    s = generate_novel(pid, svc.projects, svc.retriever, quiet, lambda: stop["now"])
    assert s.paused and svc.projects.completed(pid) == 1 and env.names().count("Critique") == 3
    assert s.chapter_scores[1] == 6 and s.chapter_notes[1] == ["fix it"]
    revision_1 = [c for c in env.calls if not c["schema"]][2]
    assert "EDITOR'S NOTES" in revision_1["prompt"] and "fix it" in revision_1["prompt"]

    stop["now"] = False
    env.calls.clear()
    s = generate_novel(pid, svc.projects, svc.retriever, quiet, lambda: stop["now"])
    assert s.finished and svc.projects.completed(pid) == 5 and env.names().count("MemoryUpdate") == 4
    drafts = [c["prompt"] for c in env.calls if not c["schema"]]
    assert "THIS IS THE FINAL CHAPTER" in drafts[-1] and "THIS IS THE FINAL CHAPTER" not in drafts[0]
    assert "unlimited storage space" in drafts[0]
    owner = next(n for n in s.character_states)
    assert s.character_states[owner].inventory == ["silver key"] and s.character_states[owner].physical_status == "healthy"

    chapters = svc.projects.chapters(pid)
    assert to_markdown(s.outline, chapters).count("\n## Chapter ") == 5
    z = zipfile.ZipFile(io.BytesIO(to_epub(s.outline, [*chapters[:4], chapters[4] + "\n\n<bad & tag>\n\n* * *\n\nEnd"])))
    assert sum("chapter_" in n for n in z.namelist()) == 5
    assert b"&lt;bad &amp; tag&gt;" in z.read(next(n for n in z.namelist() if "chapter_005" in n))

    svc.projects.rewind(pid, 2)
    st = svc.projects.load_state(pid)
    assert st.current_chapter == 3 and set(st.chapter_scores) == {1, 2}


def script_reviews(monkeypatch, replies):
    """Critic replies in order: a score, or None for a reply that cannot be read. Later chapters score 9."""
    from src.generation import engine
    real, queue = engine.generate_structured, list(replies)

    def fake_structured(schema, *a, **k):
        if schema is not Critique:
            return real(schema, *a, **k)
        s = queue.pop(0) if queue else 9
        if s is None:
            raise LLMOutputError("unreadable")
        return Critique(lore_score=s, voice_score=s, pacing_score=s, revision_notes=["fix it"])

    monkeypatch.setattr(engine, "generate_structured", fake_structured)
    return queue


def test_unreadable_review_is_not_a_pass(svc, books, monkeypatch):
    pid = svc.projects.create(plan(svc, books))
    script_reviews(monkeypatch, [None])
    monkeypatch.setattr("src.generation.engine.automatic_checks", lambda s: [])
    seen = []
    s = generate_novel(pid, svc.projects, svc.retriever, lambda f, m: seen.append(m), lambda: True)
    assert svc.projects.completed(pid) == 1 and svc.projects.chapters(pid)[0].strip()  # the chapter is kept
    assert s.chapter_scores == {1: None} and svc.projects.load_state(pid).chapter_scores == {1: None}
    assert any("Chapter 1 saved (not reviewed)" in m for m in seen)
    s = generate_novel(pid, svc.projects, svc.retriever, quiet, lambda: True)  # the next chapter is scored as usual
    assert s.chapter_scores == {1: None, 2: 9} and s.reviewed


def test_unreadable_review_keeps_the_scored_draft(svc, books, monkeypatch):
    pid = svc.projects.create(plan(svc, books))
    script_reviews(monkeypatch, [7, None])
    monkeypatch.setattr("src.generation.engine.automatic_checks", lambda s: [])
    s = generate_novel(pid, svc.projects, svc.retriever, quiet, lambda: True)
    assert s.chapter_scores == {1: 7} and s.chapter_notes == {1: ["fix it"]}


def test_code_checks_still_force_revision_without_a_review(svc, books, monkeypatch):
    pid = svc.projects.create(plan(svc, books))
    script_reviews(monkeypatch, [None, None])
    checks = [["too short", "repeated"], []]
    monkeypatch.setattr("src.generation.engine.automatic_checks", lambda s: checks.pop(0))
    s = generate_novel(pid, svc.projects, svc.retriever, quiet, lambda: True)
    assert not checks and s.chapter_scores == {1: None} and s.chapter_notes == {1: []}  # the fixed draft was kept


def test_unlimited_storage_is_enforced(svc, books):
    from src.generation.engine import automatic_checks
    from src.models import NovelState
    o = plan(svc, books)
    s = NovelState(project_id="x", outline=o)
    s.beat.characters_present = [o.mc_name]
    s.current_chapter_draft = f"{o.mc_name} looked down. SLOTS 12/20. " + "word " * 1500
    assert any("unlimited" in i for i in automatic_checks(s))
    s.current_chapter_draft = s.current_chapter_draft.replace("12/20", "12")
    assert automatic_checks(s) == []


def test_crash_mid_novel_resumes(svc, env, books):
    pid = svc.projects.create(plan(svc, books))
    env.fail_after = len(env.calls) + 6
    with pytest.raises(Exception):
        generate_novel(pid, svc.projects, svc.retriever, quiet)
    assert svc.projects.completed(pid) == 1
    env.fail_after = None
    assert generate_novel(pid, svc.projects, svc.retriever, quiet).finished


def test_summary_stays_bounded(env):
    text = "\n".join(f"Ch {i}: " + "word " * 150 for i in range(1, 20))
    assert len(bound_summary(text).split()) <= 1200
