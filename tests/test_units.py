"""Parsing, cleaning, chunking, pacing and model-discovery behaviour."""
import re

import httpx
import pytest
from pydantic import BaseModel

from src.ingestion import loaders
from src.ingestion.chunking import CHUNK_SIZE, chunk_chapters
from src.ingestion.cleaning import clean_text, is_chapter_heading, split_chapters
from src.llm import (
    LLMUnavailable, discover_model, extract_json, generate_structured, generate_text, strip_reasoning,
)
from src.models import Chapter, SceneNotes, SectionNotes
from src.planning.arc_compressor import compress_arc, split_acts
from tests.conftest import make_pdf

BODY = "The rain fell on the old city and nobody spoke of it. " * 12


@pytest.mark.parametrize("raw,want", [
    ('<think>{"x":0}</think>{"a": 1}', {"a": 1}),
    ('no opening tag</think>\n```json\n{"a": [1, 2,],}\n```', {"a": [1, 2]}),
    ('Here: {"a": "cut off in the mid', {"a": "cut off in the mid"}),
    ('{"a": 1, "b": {"c": [1, 2', {"a": 1, "b": {"c": [1, 2]}}),
    ('{"a": "line\nbreak"} trailing', {"a": "line\nbreak"}),
    ('Use {braces} then {"a": 1}', {"a": 1}),
])
def test_extract_json(raw, want):
    assert extract_json(raw) == want


def test_strip_reasoning_unclosed():
    assert strip_reasoning("<think>never ends") == ""
    assert strip_reasoning("Hello <think>x</think>world") == "Hello world"


def test_lenient_fields():
    n = SceneNotes.model_validate({"summary": None, "themes": "a\nb", "key_events": [{"e": "x", "f": "y"}]})
    assert (n.summary, n.themes, n.key_events) == ("", ["a", "b"], ["x: y"])


def test_discovery_prefers_loaded_chat_model_and_applies_ctx(env):
    env.models = ["other:1b", *env.models]
    m = discover_model()
    assert m.base_name == "testmodel:7b" and m.how == "currently loaded"
    assert m.name == "mvc-testmodel-7b-ctx32768"
    assert env.created == [{"model": m.name, "from": "testmodel:7b", "parameters": {"num_ctx": 32768}, "stream": False}]
    env.loaded = [m.name + ":latest"]  # the alias is now the loaded model: do not alias the alias
    discover_model(refresh=True)
    assert len(env.created) == 1


def test_discovery_errors(env, monkeypatch):
    env.models, env.loaded = ["nomic-embed-text"], []
    with pytest.raises(LLMUnavailable, match="no chat model"):
        discover_model(refresh=True)


@pytest.mark.parametrize("mode,calls", [("clean", 1), ("messy", 1), ("unsupported", 2)])
def test_structured_output_modes(env, mode, calls):
    class Thing(BaseModel):
        """A thing."""
        name: str
        tags: list[str] = []
    env.json_mode = mode
    assert generate_structured(Thing, "s", "u").name == "name text"
    assert len(env.calls) == calls


def test_long_prompt_is_trimmed_but_keeps_instructions(env):
    generate_text("s", "x " * 200_000 + "FINAL INSTRUCTION")
    p = env.calls[-1]["prompt"]
    assert p.endswith("FINAL INSTRUCTION") and len(p) / 3.6 < 32768
    assert env.calls[-1]["body"]["max_tokens"] == 8192


# --- Cleaning and chapters ---
def test_headings():
    for good in ["Chapter 1", "CHAPTER XII", "## Chapter Twenty-One: The Gate", "Book Two", "Prologue", "Chapter 3. The Fall"]:
        assert is_chapter_heading(good), good
    for bad in ["Part one of the plan was simple.", "Chapter and verse", "He read the chapter 3 times", ""]:
        assert not is_chapter_heading(bad), bad


def test_contents_page_is_dropped_and_numbers_kept():
    toc = "Contents\n\nPrologue\n\nChapter 1\n\nChapter 2\n\n"
    text = toc + "\n\n".join(f"{h}\n\n{BODY}" for h in ["Prologue", "Chapter 1", "Chapter 2", "Epilogue"])
    assert [(c.num, c.title) for c in split_chapters(text)] == [
        (0, "Prologue"), (1, "Chapter 1"), (2, "Chapter 2"), (3, "Epilogue")]


def test_contents_page_followed_by_front_matter():
    toc = "FOREWORD\nCHAPTER I The Hills\nCHAPTER II The Escape\nCHAPTER III The Cave\n\nILLUSTRATIONS\n\n" + BODY
    heads = ["FOREWORD", "CHAPTER I\nTHE HILLS", "CHAPTER II\nTHE ESCAPE", "CHAPTER III\nTHE CAVE"]
    got = split_chapters(toc + "\n\n" + "\n\n".join(f"{h}\n\n{BODY}" for h in heads))
    assert [(c.num, c.title) for c in got] == [
        (0, "FOREWORD"), (1, "CHAPTER I: THE HILLS"), (2, "CHAPTER II: THE ESCAPE"), (3, "CHAPTER III: THE CAVE")]


def test_restarting_numbers_become_sequential():
    text = "\n\n".join(f"{h}\n\n{BODY}" for h in ["Chapter 1", "Chapter 2", "Chapter 1", "Chapter 2"])
    assert [c.num for c in split_chapters(text)] == [1, 2, 3, 4]


def test_bare_roman_and_no_headings():
    assert [c.num for c in split_chapters("\n\n".join(f"{r}\n\n{BODY}" for r in ["I", "II", "III", "IV"]))] == [1, 2, 3, 4]
    assert len(split_chapters(BODY)) == 1


def test_boilerplate():
    t = clean_text("x\n*** START OF THE PROJECT GUTENBERG EBOOK A ***\nReal.\nAdvertisement\n~~~\nMore.\n"
                   "*** END OF THE PROJECT GUTENBERG EBOOK A ***\nlicence")
    assert t == "Real.\n* * *\nMore."


def test_pdf_loader(tmp_path):
    title, chapters = loaders.load_pdf(make_pdf(tmp_path / "a.pdf", "The Lantern", "Kael Dorn"))
    assert title == "The Lantern" and [c.num for c in chapters] == [1, 2, 3]
    text = "\n".join(c.text for c in chapters)
    assert "THE LANTERN" not in text and "warring clouds" in text
    assert not re.search(r"^\d+$", text, re.M)


def test_scanned_pdf_is_rejected(tmp_path):
    import pymupdf as fitz
    d = fitz.open(); d.new_page(); d.save(tmp_path / "s.pdf")
    with pytest.raises(loaders.IngestionError, match="scanned"):
        loaders.load_pdf(tmp_path / "s.pdf")


def test_chunks_respect_chapters_and_overlap():
    para = "“We should leave,” said Mira. " + "The lantern guttered in the wind as they argued. " * 6
    text = "\n\n".join(f"{i} {para}" for i in range(20)) + "\n\n* * *\n\n" + para
    chunks = chunk_chapters("b", "B", [Chapter(num=4, title="t", text=text), Chapter(num=5, title="u", text="Unique ending. " * 9)])
    assert all(len(c.text) <= CHUNK_SIZE for c in chunks) and len(chunks) > 4
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert "Unique" not in "".join(c.text for c in chunks if c.chapter_num == 4)
    assert not any("* * *" in c.text[:6] for c in chunks)


def _site(pages: dict[str, str]):
    return httpx.MockTransport(lambda r: httpx.Response(200, text=pages[r.url.path], headers={"content-type": "text/html"})
                               if r.url.path in pages else httpx.Response(404))


@pytest.fixture
def web(monkeypatch):
    real = httpx.Client

    def use(pages):
        monkeypatch.setattr(loaders.httpx, "Client", lambda **k: real(transport=_site(pages), **k))
        monkeypatch.setattr(loaders.time, "sleep", lambda s: None)
    return use


def test_web_index_newest_first(web):
    paras = "".join(f"<p>{BODY}</p>" for _ in range(3))
    pages = {f"/b/chapter-{i}": f"<html><body><nav>Menu</nav><article><h1>Chapter {i}</h1>{paras}<p>Advertisement</p></article></body></html>" for i in (1, 2, 3)}
    pages["/b"] = "<title>My Serial | Site</title><body>" + "".join(f'<a href="/b/chapter-{i}">Chapter {i}</a>' for i in (3, 2, 1)) + "</body>"
    web(pages)
    title, ch = loaders.load_url("https://x.test/b")
    assert title == "My Serial" and [c.num for c in ch] == [1, 2, 3]
    assert "Advertisement" not in ch[0].text and "Menu" not in ch[0].text


def test_web_single_page_and_robots(web):
    html = "<title>One Page</title><body>" + "".join(f"<h2>CHAPTER {r}</h2>" + f"<p>{BODY}</p>" * 4 for r in ("I", "II", "III")) + "</body>"
    web({"/one": html})
    assert [c.num for c in loaders.load_url("https://x.test/one")[1]] == [1, 2, 3]
    web({"/one": html, "/robots.txt": "User-agent: *\nDisallow: /"})
    with pytest.raises(loaders.IngestionError, match="does not allow"):
        loaders.load_url("https://x.test/one")


def test_name_merging():
    from src.extraction.story_bible import canonical_names
    def note(*names):
        return SectionNotes(chapter_num=1, window=0, summary="s", characters=[{"name": n} for n in names])
    m = canonical_names([note("Harry Potter", "Harry", "Mr. Potter", "James Potter", "Lord Vane", "Vane", "he")])
    assert m["harry"] == "Harry Potter"
    assert m["mr potter"] == "Mr. Potter"  # ambiguous between two Potters, so kept apart
    assert m["vane"] == m["lord vane"] and "he" not in m


# --- Pacing ---
@pytest.mark.parametrize("n", range(5, 61))
def test_pacing_invariants(n):
    acts = split_acts(n)
    assert sum(acts) == n and all(a >= 1 for a in acts)
    assert all(abs(a - n * s) < 1 for a, s in zip(acts, (0.2, 0.5, 0.3)))
    guests = [f"G{i}" for i in range(6)]
    p = compress_arc(n, ["t1", "t2", "t3"], guests, True)
    assert [s.chapter_num for s in p.slots] == list(range(1, n + 1))
    assert sorted(g for s in p.slots for g in s.introduces) == guests
    climax = [s for s in p.slots if s.phase.startswith("Climax")]
    assert len(climax) == 1 and climax[0].act == 3 and climax[0].chapter_num < n and climax[0].tension == 10
    assert p.slots[-1].phase.startswith("Resolution")
    assert {s.theme for s in p.slots} == {"t1", "t2", "t3"}
    assert max(s.power_milestone for s in p.slots) == p.power_milestones >= 2


def test_final_chapter_is_never_planned_alone():
    from src.planning.architect import batch_size
    for n in range(5, 61):
        done, sizes = 0, []
        while done < n:
            sizes.append(batch_size(done, n))
            done += sizes[-1]
        assert done == n and sizes[-1] >= 2 and max(sizes) <= 4


def test_reference_splits():
    assert [split_acts(n) for n in (5, 10, 25, 40)] == [(1, 2, 2), (2, 5, 3), (5, 12, 8), (8, 20, 12)]


# --- Server options ---
def test_key_file_thinking_and_penalty(env, monkeypatch, tmp_path):
    from src import config
    (tmp_path / "k").write_text("secret\n")
    for k, v in {"LOCAL_API_KEY_FILE": str(tmp_path / "k"), "LLM_THINKING": "off", "LLM_PRESENCE_PENALTY": "0"}.items():
        monkeypatch.setenv(k, v)
    config.get_settings.cache_clear()
    assert config.get_settings().api_key == "secret"
    assert (config.get_settings().data_dir / ".gitignore").read_text() == "*\n"
    generate_text("s", "u")
    body = env.calls[-1]["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["presence_penalty"] == 0


# --- Citations ---
@pytest.mark.parametrize("text,want,removed", [
    ("Fact [Tide Ledger - Chapter 1].", "Fact [Tide Ledger - Chapter 1].", 0),
    ("He negotiates [Known Relationships].", "He negotiates.", 1),
    ("A [Source 2] and B [Passage].", "A and B.", 2),
    ("X [Tide Ledger - Chapter 9].", "X.", 1),
    ("X [Other Book - Chapter 1].", "X.", 1),
    ("X [Tide Ledger].", "X.", 1),
    ("X [tide ledger, ch. 2].", "X [Tide Ledger - Chapter 2].", 0),
    ("X [Tide Ledger - Chapters 1 and 9].", "X [Tide Ledger - Chapter 1].", 1),
    ("X [Tide Ledger - Chapter 1; Known Relationships].", "X [Tide Ledger - Chapter 1].", 1),
    ("X [Tide Ledger - Chapter 1; Iron: Part 2 - Chapter 4].", "X [Tide Ledger - Chapter 1] [Iron: Part 2 - Chapter 4].", 0),
    ("He [sic] said [she] left. [link](http://x.y/1)", "He [sic] said [she] left. [link](http://x.y/1)", 0),
])
def test_citation_check(text, want, removed):
    from src.models import GraphFact, Passage
    from src.rag_agent.agent import verify_citations
    ps = [Passage(text="", book_id="a", book_title="Tide Ledger", chapter_num=n, chunk_index=n) for n in (1, 2)]
    fs = [GraphFact(source="a", relation="r", target="b", book_id="b", book_title="Iron: Part 2", chapters=[4])]
    out, gone = verify_citations(text, ps, fs)
    assert (out, len(gone)) == (want, removed)


def test_joined_letters_are_split():
    assert clean_text("The \ufb01rst e\ufb00ort of the o\ufb03cer") == "The first effort of the officer"


def test_each_part_of_a_question_gets_its_share():
    from src.models import Passage
    from src.rag_agent.retrieval import HybridRetriever

    ps = [Passage(book_id="b", book_title="B", chapter_num=i, chunk_index=i, text=t)
          for i, t in enumerate(["king one", "king two", "king three", "gravity"])]

    class Store:
        def search(self, q, books, limit):
            return [p.model_copy() for p in ps[:limit]]

    class Rank:
        def score(self, q, texts):
            return [0.9 if "king" in q and "king" in t else 0.4 if "gravity" in q and "gravity" in t else 0.0 for t in texts]

    # The explanation is only found by looking further down the vector results.
    ps[3:3] = [Passage(book_id="b", book_title="B", chapter_num=9, chunk_index=10 + i, text=f"filler {i}") for i in range(16)]
    r = HybridRetriever(Store(), Rank(), None)
    q = "who is the king and why gravity"
    assert "gravity" not in [p.text for p in r.search([q], ["b"], top_k=2)]
    got = r.search([q], ["b"], top_k=2, needs=["who is the king", "why gravity"])
    assert [p.text for p in got] == ["king one", "gravity"]
