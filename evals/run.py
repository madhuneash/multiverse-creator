"""Scores book search, cited answers and character notes on two invented stories.

  search   does the right chapter come first? Needs the embedding and reranker models, not the LLM.
  answers  are the facts right, does a citation point at the right chapter, and does it say so when the books
           don't cover something? Uses the LLM server in .env.
  notes    are the main characters found when a book is read into a Story Bible? Uses the LLM server.

  .venv\\Scripts\\python evals\\run.py [--part search|answers|notes|all] [--save-baseline]

Your own library is never opened: everything happens in a temporary folder. Exits with 1 if a score falls more
than its margin below evals/baseline.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
MARGIN = {"search": 0.1, "answers": 6.0, "notes": 17.0}  # points: answers and notes vary a little from run to run


def chapters(path: Path):
    from src.models import Chapter
    out = []
    for i, part in enumerate(re.split(r"(?m)^# ", path.read_text(encoding="utf-8"))[1:], 1):
        heading, text = part.split("\n", 1)
        out.append(Chapter(num=i, title=heading.split(": ", 1)[1], text=text.strip()))
    return out


def said(want: str, answer: str) -> bool:
    return any(w in answer.lower() for w in want.lower().split("|"))


def percent(marks: list[bool]) -> float:
    return round(100 * sum(marks) / len(marks), 1) if marks else 0.0


def search(services, ids, questions) -> dict[str, float]:
    first, third, ranks = [], [], []
    for q in questions:
        if q.get("missing"):
            continue
        found = services.retriever.search([q["ask"]], [ids[b] for b in q["in"]], top_k=8, balance=len(q["want"]) > 1, needs=[q["ask"]])
        places = [(p.book_id, p.chapter_num) for p in found]
        at = [places.index((ids[b], c)) + 1 if (ids[b], c) in places else 99 for b, c in q["want"]]
        first.append(min(at) == 1)
        third.append(max(at) <= 3)
        ranks.append(1 / min(at) if min(at) < 99 else 0)
        if max(at) > 3:
            print(f"  LOW    {q['id']}: the right chapter came at {max(at) if max(at) < 99 else 'nowhere'}")
    out = {"search.first": percent(first), "search.in_top_3": percent(third), "search.mean_rank_score": round(100 * sum(ranks) / len(ranks), 1)}
    print(f"search   {len(first)} questions   right chapter first {out['search.first']}%   in the first three {out['search.in_top_3']}%")
    return out


NOT_COVERED = re.compile(r"(?i)\b(not (?:cover|mention|contain|say|state|give|provide|include|address|describe|support|specif)|n't (?:cover|mention|contain|say|state|give|"
                         r"provide|find|include|address|describe|support|specif|kill)|no (?:mention|information|evidence|record|reference|passage|source)|did not kill|never (?:kill|mention)|nothing about|nowhere)")


def answers(services, ids, titles, questions) -> dict[str, float]:
    from src.rag_agent.agent import ask
    facts, cited, honest, clean, started = [], [], [], [], time.time()
    for q in questions:
        state = ask(services.retriever, q["ask"], [ids[b] for b in q["in"]])
        text, marks = state.answer, {}
        refs = {(t, int(n)) for t, n in re.findall(r"\[([^\[\]]+?) - Chapter (\d+)\]", text)}
        if q.get("missing"):
            marks["says it is not covered"] = bool(NOT_COVERED.search(text)) and not any(said(w, text) for w in q.get("never_say", []))
            honest.append(marks["says it is not covered"])
        else:
            marks["facts"] = all(said(w, text) for w in q["say"])
            marks["citation"] = all((titles[b], c) in refs for b, c in q["want"])
            facts.append(marks["facts"])
            cited.append(marks["citation"])
        marks["no invented citation"] = not state.removed_citations
        clean.append(marks["no invented citation"])
        wrong = [k for k, v in marks.items() if not v]
        print(f"  {'WRONG' if wrong else 'ok   '}  {q['id']:<20} {', '.join(wrong)}", flush=True)
        if wrong:
            print("           said: " + re.sub(r"\s+", " ", text)[:400] + (f"   removed: {state.removed_citations}" if state.removed_citations else ""), flush=True)
    out = {"answers.facts": percent(facts), "answers.cited_right_chapter": percent(cited),
           "answers.honest_when_missing": percent(honest), "answers.no_invented_citations": percent(clean)}
    print(f"answers  {len(questions)} questions   facts {out['answers.facts']}%   right chapter cited {out['answers.cited_right_chapter']}%   "
          f"honest when not covered {out['answers.honest_when_missing']}%   no invented citations {out['answers.no_invented_citations']}%   "
          f"{(time.time() - started) / len(questions):.0f}s each")
    return out


def notes(services, ids, people) -> dict[str, float]:
    from src.extraction.story_bible import extract_story_bible
    found = []
    for book, names in people.items():
        extract_story_bible(services.library.get(ids[book]), services.library, lambda f, m: None)
        listed = [c.name.lower() for c in services.library.bible(ids[book]).major_characters]
        for n in names:
            found.append(any(n.split()[-1].lower() in x or n.split()[0].lower() in x for x in listed))
            if not found[-1]:
                print(f"  MISSED {n}: the notes list {listed}")
    out = {"notes.main_characters": percent(found)}
    print(f"notes    main characters found {out['notes.main_characters']}%")
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["search", "answers", "notes", "all"], default="all")
    p.add_argument("--save-baseline", action="store_true")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    spec = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.environ["DATA_DIR"] = tmp  # before the settings are read: never the real library
        from src.ingestion.pipeline import _register
        from src.services import create_services
        services = create_services()
        files = {"salt": "the_salt_lantern.txt", "clock": "clockwork_orchard.txt"}
        ids = {}
        for key, title in spec["books"].items():
            meta = _register(services.library, title, files[key], chapters(HERE / "books" / files[key]))
            services.store.index(services.library.chunks(meta.book_id))
            ids[key] = meta.book_id
        scores: dict[str, float] = {}
        if a.part in ("search", "all"):
            scores |= search(services, ids, spec["questions"])
        if a.part != "search":
            from src.llm import LLMUnavailable, discover_model
            try:
                discover_model()
            except LLMUnavailable as e:
                print(f"answers and notes not scored: {e}")
            else:
                if a.part in ("answers", "all"):
                    scores |= answers(services, ids, spec["books"], spec["questions"])
                if a.part in ("notes", "all"):
                    scores |= notes(services, ids, spec["people"])
        services.store.client.close()
    file = HERE / "baseline.json"
    kept = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    dropped = [f"{k}: {v}, was {kept[k]}" for k, v in scores.items() if k in kept and v < kept[k] - MARGIN[k.split(".")[0]]]
    for d in dropped:
        print("  DROPPED " + d)
    if a.save_baseline:
        file.write_text(json.dumps({**kept, **scores}, indent=1) + "\n", encoding="utf-8")
        print("Baseline saved.")
    return 1 if dropped and not a.save_baseline else 0


if __name__ == "__main__":
    sys.exit(main())
