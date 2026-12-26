"""Model-agnostic local LLM access: discovery, defensive parsing, structured calls."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APITimeoutError, OpenAIError
from pydantic import BaseModel, ValidationError

from src.config import get_settings
from src.utils import est_tokens, fit_tokens

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_NON_CHAT = re.compile(r"embed|bge-|rerank|minilm|e5-|whisper|clip", re.I)
_ALIAS_PREFIX = "mvc-"
_DISCOVERY_TTL = 60.0
_lock = threading.Lock()
_cached: tuple[float, "ActiveModel"] | None = None


class LLMUnavailable(RuntimeError):
    """The local server cannot be reached or has no usable model."""


class LLMOutputError(RuntimeError):
    """The model responded, but nothing usable could be recovered."""


# --- Discovery ------------------------------------------------------------------------------
@dataclass(frozen=True)
class ActiveModel:
    name: str        # what is sent to the server
    base_name: str   # what the user recognises
    how: str         # how it was chosen
    server: str      # ollama | lmstudio | openai-compatible
    warning: str = ""


def _get_json(client: httpx.Client, url: str) -> Any | None:
    try:
        r = client.get(url)
        if r.status_code in {401, 403} and url.endswith("/v1/models"):
            raise LLMUnavailable("The local LLM server rejected the API key. Set LOCAL_API_KEY or LOCAL_API_KEY_FILE in .env.")
        return r.json() if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


def _apply_ollama_ctx(client: httpx.Client, root: str, base: str, num_ctx: int) -> tuple[str, str]:
    """Return (model_name, warning). Ollama's /v1 API ignores num_ctx, so bake it into an alias."""
    alias = f"{_ALIAS_PREFIX}{re.sub(r'[^A-Za-z0-9._-]+', '-', base)}-ctx{num_ctx}"
    try:
        tags = _get_json(client, f"{root}/api/tags") or {}
        if not any(m.get("name", "").split(":")[0] == alias for m in tags.get("models", [])):
            r = client.post(
                f"{root}/api/create",
                json={"model": alias, "from": base, "parameters": {"num_ctx": num_ctx}, "stream": False},
                timeout=120,
            )
            r.raise_for_status()
        return alias, ""
    except httpx.HTTPError as e:
        return base, (
            f"Could not apply NUM_CTX={num_ctx} ({e}). Ollama will use its own default context, "
            "which may silently truncate prompts. Set OLLAMA_CONTEXT_LENGTH on the server instead."
        )


def discover_model(refresh: bool = False) -> ActiveModel:
    """Resolve the model to use, honouring LOCAL_MODEL_NAME or auto-detecting it."""
    global _cached
    with _lock:
        if not refresh and _cached and time.monotonic() - _cached[0] < _DISCOVERY_TTL:
            return _cached[1]
        s = get_settings()
        with httpx.Client(timeout=5, headers={"Authorization": f"Bearer {s.api_key}"}) as client:
            listing = _get_json(client, f"{s.base_url}/models")
            if listing is None:
                raise LLMUnavailable(
                    f"No local LLM server answered at {s.base_url}. Start Ollama or LM Studio, "
                    "or correct LOCAL_BASE_URL in .env."
                )
            ids = [m["id"] for m in (listing.get("data") or []) if m.get("id")]
            running = _get_json(client, f"{s.server_root}/api/ps")
            is_ollama = isinstance(running, dict) and "models" in running
            loaded: list[str] = []
            server = "openai-compatible"
            if is_ollama:
                server = "ollama"
                loaded = [m.get("name", "") for m in running["models"] or []]
            else:
                lm = _get_json(client, f"{s.server_root}/api/v0/models")
                if isinstance(lm, dict) and isinstance(lm.get("data"), list):
                    server = "lmstudio"
                    loaded = [m["id"] for m in lm["data"] if m.get("state") == "loaded"]

            if s.model_name.lower() != "auto":
                base, how = s.model_name, "set in .env"
            else:
                chat_loaded = [n for n in loaded if n and not _NON_CHAT.search(n)]
                chat_ids = [n for n in ids if not _NON_CHAT.search(n)]
                if chat_loaded:
                    base, how = chat_loaded[0], "currently loaded"
                elif chat_ids:
                    originals = [n for n in chat_ids if not n.startswith(_ALIAS_PREFIX)]
                    base, how = (originals or chat_ids)[0], "first available (none loaded)"
                else:
                    raise LLMUnavailable(
                        f"The server at {s.base_url} is running but has no chat model. "
                        "Install one, for example with `ollama pull <model>`."
                    )

            name, warning = base, ""
            if not is_ollama and server == "openai-compatible":
                props = _get_json(client, f"{s.server_root}/props")  # llama.cpp only
                if isinstance(props, dict) and "default_generation_settings" in props:
                    server = "llama.cpp"
                    n_ctx = (props["default_generation_settings"] or {}).get("n_ctx") or 0
                    if 0 < n_ctx < s.num_ctx:
                        warning = f"The server's context is {n_ctx:,} tokens. Lower NUM_CTX in .env to match it."
            already_applied = base.split(":")[0].endswith(f"-ctx{s.num_ctx}")
            if is_ollama and s.ollama_apply_num_ctx and not already_applied:
                # A loaded alias built for a different NUM_CTX is a fine parent too.
                name, warning = _apply_ollama_ctx(client, s.server_root, base, s.num_ctx)
            model = ActiveModel(name, base, how, server, warning)
            _cached = (time.monotonic(), model)
            return model


def get_local_llm(temperature: float = 0.7, max_tokens: int | None = None) -> ChatOpenAI:
    """Chat client for the active local model. No model name is ever hardcoded."""
    s = get_settings()
    out = min(max_tokens or s.max_output_tokens, s.num_ctx // 2)
    # ChatOpenAI renames max_tokens to max_completion_tokens, which some local servers ignore.
    extra: dict[str, Any] = {"max_tokens": out}
    if s.thinking in {"on", "off"}:
        extra["chat_template_kwargs"] = {"enable_thinking": s.thinking == "on"}
    if s.presence_penalty is not None:
        extra["presence_penalty"] = s.presence_penalty
    return ChatOpenAI(
        base_url=s.base_url,
        api_key=s.api_key,
        model=discover_model().name,
        temperature=temperature,
        timeout=s.llm_timeout,
        max_retries=1,
        extra_body=extra,
    )


# --- Defensive output cleaning --------------------------------------------------------------
def strip_reasoning(text: str) -> str:
    """Remove <think> blocks, including unclosed ones and a lone closing tag."""
    text = re.sub(r"<(think|thinking|reasoning)>.*?</\1>", "", text, flags=re.S | re.I)
    text = re.sub(r"^.*?</(?:think|thinking|reasoning)>", "", text, flags=re.S | re.I)
    text = re.sub(r"<(?:think|thinking|reasoning)>.*\Z", "", text, flags=re.S | re.I)
    return text.strip()


def _close_truncated(text: str) -> str:
    """Close any string, object or array left open by a cut-off response."""
    stack: list[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if esc:
        text = text[:-1]
    if in_str:
        text += '"'
    text = re.sub(r"[,:]\s*\Z", lambda m: ":null" if ":" in m.group() else "", text)
    return text + "".join(reversed(stack))


def extract_json(raw: str) -> Any:
    """Recover a JSON value from arbitrary model output."""
    text = strip_reasoning(raw)
    text = re.sub(r"```[a-zA-Z]*\s*", "", text)
    decoder = json.JSONDecoder(strict=False)
    best: Any = None
    best_len = 0
    pos = 0
    while (m := re.compile(r"[{\[]").search(text, pos)) is not None:
        try:
            value, end = decoder.raw_decode(text, m.start())
            if end - m.start() > best_len and value:
                best, best_len = value, end - m.start()
            pos = end
        except json.JSONDecodeError:
            if best is None:
                candidate = re.sub(r",\s*([}\]])", r"\1", text[m.start():])
                for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", _close_truncated(candidate))):
                    try:
                        value, _ = decoder.raw_decode(attempt)
                        if value:
                            return value
                    except json.JSONDecodeError:
                        continue
            pos = m.end()
    if best is None:
        raise ValueError("no JSON found in model output")
    return best


def _require_all(node: Any) -> Any:
    """Mark every property required, so grammar-constrained models do not skip optional ones."""
    if isinstance(node, dict):
        node = {k: _require_all(v) for k, v in node.items() if k != "default"}
        if isinstance(node.get("properties"), dict):
            node["required"] = list(node["properties"])
        return node
    return [_require_all(v) for v in node] if isinstance(node, list) else node


def _validate(value: Any, schema: type[T]) -> T:
    if isinstance(value, list):  # bare list for a model that wraps a single list
        list_fields = [n for n, f in schema.model_fields.items() if "list" in str(f.annotation).lower()]
        if len(list_fields) == 1:
            value = {list_fields[0]: value}
        elif len(value) == 1:
            value = value[0]
    if isinstance(value, dict) and len(value) == 1:  # {"SchemaName": {...}}
        inner = next(iter(value.values()))
        if isinstance(inner, dict) and next(iter(value)) not in schema.model_fields:
            value = inner
    return schema.model_validate(value)


# --- Calls ----------------------------------------------------------------------------------
def _messages(system: str, user: str, out_tokens: int) -> list:
    budget = get_settings().prompt_budget(out_tokens) - est_tokens(system)
    if est_tokens(user) > budget:
        # Instructions sit at the end of our prompts, so keep the tail and trim the middle.
        log.warning("Prompt over budget (%d > %d tokens); trimming", est_tokens(user), budget)
        tail = user[-int(budget * 3.6 * 0.4):]
        user = fit_tokens(user, int(budget * 0.58)) + "\n\n" + tail
    return [SystemMessage(content=system), HumanMessage(content=user)]


def _invoke(runnable: Any, messages: list) -> Any:
    try:
        return runnable.invoke(messages)
    except APITimeoutError as e:
        raise LLMUnavailable("The local model timed out. Raise LLM_TIMEOUT_SECONDS or use a smaller model.") from e
    except APIConnectionError as e:
        raise LLMUnavailable(f"Lost connection to the local LLM server at {get_settings().base_url}.") from e


def _content(msg: Any) -> str:
    c = getattr(msg, "content", "") or ""
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))


def generate_text(system: str, user: str, temperature: float = 0.7, max_tokens: int | None = None) -> str:
    """Plain-text completion with reasoning removed. Retries once on an empty answer."""
    s = get_settings()
    out = max_tokens or s.max_output_tokens
    for attempt in range(2):
        msg = _invoke(get_local_llm(temperature, out), _messages(system, user, out))
        text = strip_reasoning(_content(msg))
        if text:
            if (msg.response_metadata or {}).get("finish_reason") == "length":
                end = max(text.rfind(p) for p in (". ", ".\n", '."', ".”", "! ", "? ", '!"', '?"', "!”", "?”"))
                if end > len(text) * 0.5:
                    text = text[: end + 2].rstrip()
            return text
        out = min(out * 2, s.num_ctx // 2)  # reasoning probably consumed the whole budget
    raise LLMOutputError(
        "The model returned an empty answer twice. If it is a reasoning model, raise MAX_OUTPUT_TOKENS."
    )


def generate_structured(
    schema: type[T], system: str, user: str, temperature: float = 0.2, max_tokens: int | None = None
) -> T:
    """Schema-constrained call via with_structured_output, then defensive recovery, then retries."""
    s = get_settings()
    out = max_tokens or s.max_output_tokens
    js = _require_all(schema.model_json_schema())
    js.setdefault("description", schema.__name__)
    error = "unknown"

    # Attempt 1: native structured output. A dict schema keeps the raw text when parsing fails.
    try:
        runnable = get_local_llm(temperature, out).with_structured_output(
            js, method="json_schema", include_raw=True
        )
        result = _invoke(runnable, _messages(system, user, out))
        try:
            if result.get("parsed"):
                return _validate(result["parsed"], schema)
            return _validate(extract_json(_content(result["raw"])), schema)
        except (ValueError, ValidationError) as e:
            error = str(e)[:600]
    except LLMUnavailable:
        raise
    except (OpenAIError, ValueError, TypeError) as e:  # server without json_schema support
        error = f"structured output unsupported: {e}"[:600]
        log.info("Falling back to prompted JSON: %s", error)

    # Attempts 2-3: describe the schema in the prompt and feed the error back.
    for _ in range(2):
        prompt = (
            f"{user}\n\nReturn ONLY one JSON object that matches this JSON Schema, with no commentary "
            f"and no markdown:\n{json.dumps(js, ensure_ascii=False)}\n\nA previous attempt failed: {error}"
        )
        msg = _invoke(get_local_llm(temperature, out), _messages(system, prompt, out))
        try:
            return _validate(extract_json(_content(msg)), schema)
        except (ValueError, ValidationError) as e:
            error = str(e)[:600]
    raise LLMOutputError(f"Could not get a valid {schema.__name__} from the model: {error}")
