"""Offline fixtures: a fake Ollama server and deterministic CPU embeddings."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROSE = " ".join(["Kael raised the lantern and Mira answered him while the storm bent the towers of Veyra."] * 62)


def fill(schema: dict, defs: dict, key: str = "", prompt: str = "") -> object:
    """Generic instance of a JSON schema, for calls a test does not script."""
    if "$ref" in schema:
        return fill(defs[schema["$ref"].split("/")[-1]], defs, key, prompt)
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if t == "object":
        return {k: fill(v, defs, k, prompt) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return [fill(schema.get("items", {}), defs, key, prompt)]
    return {"integer": 1, "number": 9, "boolean": True}.get(t, f"{key} text")


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.created: list[dict] = []
        self.models = ["nomic-embed-text:latest", "testmodel:7b"]
        self.loaded = ["testmodel:7b"]
        self.scores: list[int] = []      # queue of critic scores
        self.json_mode = "clean"         # clean | messy | unsupported
        self.fail_after: int | None = None

    def names(self) -> list[str]:
        return [c["schema"] for c in self.calls]

    def structured(self, name: str, schema: dict, prompt: str) -> object:
        if name == "SceneNotes":
            return {
                "summary": "Kael meets Mira.",
                "characters": [{"name": "Kael Dorn", "actions": "raises the lantern", "abilities": ["lantern magic"]},
                               {"name": "Mira", "actions": "answers", "abilities": []}],
                "key_events": ["The storm"], "themes": ["courage"],
                "mechanics": [{"name": "Status Dashboard", "description": "A blue panel listing levels and storage slots"}],
                "dialogue_quotes": [{"speaker": "Kael", "quote": "The dashboard never lies to me, Mira."},
                                    {"speaker": "Mira", "quote": "This line was invented by the model entirely."}],
                "relations": [{"source": "Kael", "source_type": "character", "relation": "wields",
                               "target": "Status Dashboard", "target_type": "power"}],
            }
        if name == "ParsedDirective":
            return {"items": [{"kind": "power_graft", "instruction": "add a magical system dashboard to the MC",
                               "power_name": "Status Dashboard", "source_book": "Book 1", "target_character": "MC",
                               "user_modifications": ["unlimited storage space"]}]}
        if name == "_Reconciled":
            return {"mechanics": ["Shows a blue panel"], "limits": ["Withdrawals cost warmth"], "progression": ["Levels"]}
        if name == "_Beats":
            nums = [int(n) for n in re.findall(r"^Chapter (\d+) \| Act", prompt, re.M)]
            return {"chapters": [{"chapter_num": n, "act": 9, "title": f"Beat {n}", "phase": "x", "purpose": "p",
                                  "scene_beats": ["one", "two"], "characters_present": ["Kael", "Nobody"],
                                  "power_beat": "", "tension": 1, "ending_hook": "hook"} for n in nums]}
        if name == "Critique":
            s = self.scores.pop(0) if self.scores else 9
            return {"lore_score": s, "voice_score": s, "pacing_score": s, "revision_notes": ["fix it"]}
        if name == "MemoryUpdate":
            return {"summary": "Things happened.", "character_updates": [
                {"name": "Kael", "location": "Veyra", "physical_status": "", "items_gained": ["silver key"],
                 "items_lost": [], "system_upgrades": ["Level 2"], "allegiances": []}],
                "new_hooks": ["Who sent the key?"], "resolved_hooks": []}
        if name == "Grade":
            return {"sufficient": True, "better_queries": []}
        return fill(schema, schema.get("$defs", {}), prompt=prompt)

    def reply(self, body: dict) -> tuple[int, str]:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            return 500, "boom"
        prompt = body["messages"][-1]["content"]
        rf = body.get("response_format")
        schema = rf["json_schema"]["schema"] if rf else None
        if m := re.search(r"JSON Schema, with no commentary and no markdown:\n(\{.*\})\n\nA previous", prompt, re.S):
            schema = json.loads(m.group(1))
        name = rf["json_schema"]["name"] if rf else schema["title"] if schema else ""
        self.calls.append({"schema": name, "prompt": prompt, "model": body["model"], "body": body})
        if rf and self.json_mode == "unsupported":
            return 400, "response_format is not supported"
        if schema:
            text = json.dumps(self.structured(name, schema, prompt))
            if self.json_mode != "clean":
                text = f'<think>maybe {{"a": 1}}?</think>Sure!\n```json\n{text[:-1]},}}\n```\nHope it helps'
            return 200, text
        if "Answer in detail" in prompt:
            return 200, "<think>hm</think>Kael uses it [The Lantern - Chapter 1]. He also flies [The Lantern - Chapter 99]."
        n = len(self.calls)
        return 200, "<think>plan</think># Chapter 1\n\n" + "\n\n".join(f"{n}.{i} {PROSE}" for i in range(1))


def _handler(fake: FakeLLM):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None: ...

        def send(self, code: int, data: object) -> None:
            raw = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            tags = [{"name": m} for m in fake.models]
            routes = {"/v1/models": {"data": [{"id": m} for m in fake.models]},
                      "/api/ps": {"models": [{"name": m} for m in fake.loaded]}, "/api/tags": {"models": tags}}
            self.send(200, routes[self.path]) if self.path in routes else self.send(404, {})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/create":
                fake.created.append(body)
                fake.models.append(body["model"] + ":latest")
                return self.send(200, {"status": "success"})
            code, text = fake.reply(body)
            if code != 200:
                return self.send(code, {"error": {"message": text}})
            self.send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                            "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": text}}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
    return H


def embed_text(text: str) -> list[float]:
    v = [0.0] * 256
    for w in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
    size = math.sqrt(sum(x * x for x in v)) or 1
    return [x / size for x in v]


def score_text(query: str, texts: list[str]) -> list[float]:
    q = embed_text(query)
    return [sum(a * b for a, b in zip(q, embed_text(t))) for t in texts]


@pytest.fixture
def fake():
    f = FakeLLM()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(f))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    f.url = f"http://127.0.0.1:{server.server_port}/v1"
    yield f
    server.shutdown()
    server.server_close()


@pytest.fixture
def env(fake, tmp_path, monkeypatch):
    from src import config, llm
    for k, v in {"LOCAL_BASE_URL": fake.url, "LOCAL_MODEL_NAME": "auto", "DATA_DIR": str(tmp_path / "d"),
                 "NUM_CTX": "32768", "OLLAMA_APPLY_NUM_CTX": "true"}.items():
        monkeypatch.setenv(k, v)
    for k in ("LOCAL_API_KEY_FILE", "LLM_THINKING", "LLM_PRESENCE_PENALTY", "MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)  # never read the user's real .env
    config.get_settings.cache_clear()
    monkeypatch.setattr(llm, "_cached", None)
    yield fake
    config.get_settings.cache_clear()


@pytest.fixture
def svc(env, monkeypatch):
    from src.services import create_services
    from src.storage import embeddings
    monkeypatch.setattr(embeddings.Embedder, "embed", lambda self, texts, progress=None: [embed_text(t) for t in texts])
    monkeypatch.setattr(embeddings.Reranker, "score", lambda self, q, texts: score_text(q, texts))
    s = create_services()
    yield s
    s.store.client.close()


def make_pdf(path: Path, title: str, hero: str, chapters: int = 3, pages: int = 3) -> Path:
    """A PDF with running headers, page numbers, hyphenation and scene breaks."""
    import pymupdf as fitz
    doc = fitz.open()
    no = 0
    for c in range(1, chapters + 1):
        for p in range(pages):
            no += 1
            page = doc.new_page()
            page.insert_text((72, 40), f"{title.upper()}   {no}", fontsize=9)
            y = 90
            if p == 0:
                page.insert_text((72, y), f"Chapter {c}", fontsize=18)
                y += 40
            for para in range(5):
                lines = [f"{hero} walked through the city of Veyra in year {no}{para} while the war-",
                         "ring clouds rolled overhead and the bells of the seventh tower rang out,",
                         "\u201cThe dashboard never lies to me, Mira,\u201d said the lantern bearer then."]
                page.insert_text((72, y), lines, fontsize=11, fontname="helv")
                y += 70
            page.insert_text((300, 800), str(no), fontsize=9)
    doc.set_metadata({"title": title})
    doc.save(path)
    return path
