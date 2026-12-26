"""LLM client wrapper for OpenAI-compatible API."""
import json
import atexit
from functools import lru_cache
from json import JSONDecodeError
import time
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urlparse
from openai import OpenAI


@lru_cache(maxsize=None)
def _runtime_client(runtime):
    client = OpenAI(api_key=runtime.api_key, base_url=runtime.base_url,
                    timeout=runtime.timeout, max_retries=0)
    atexit.register(client.close)
    return client


@dataclass(frozen=True)
class CodeOwnedLLMConfig:
    """Immutable endpoint settings for methods with a fixed model protocol."""

    base_url: str
    api_key: str
    model: str
    temperature: float
    timeout: float
    max_tokens: int
    max_retries: int
    seed: int | None = None
    reasoning_effort: str | None = None


def _hostname(url: str) -> str:
    return (urlparse(str(url)).hostname or "").lower()


# Default model for LLM-based methods
DEFAULT_MODEL = "qwen3-4b-awq-local"


def call_llm(
    prompt,
    system_prompt=None,
    model=DEFAULT_MODEL,
    temperature=0.7,
    max_retries=3,
    runtime: CodeOwnedLLMConfig | None = None,
    response_schema: dict | None = None,
):
    """Call LLM with retry. Returns raw text response."""
    if os.environ.get("ruler_core_LLM_FAIL_FAST", "").lower() in {"1", "true", "yes"}:
        raise RuntimeError("ruler_core_LLM_FAIL_FAST requested")
    if runtime is None:
        raise ValueError("A local RULER runtime is required")
    client = _runtime_client(runtime)
    model = runtime.model
    temperature = runtime.temperature
    max_retries = runtime.max_retries
    request_seed = runtime.seed
    max_tokens = runtime.max_tokens
    reasoning_effort = runtime.reasoning_effort
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        started = time.time()
        try:
            request = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if request_seed is not None:
                request["seed"] = request_seed
            if reasoning_effort is not None:
                request["reasoning_effort"] = reasoning_effort
            if response_schema is not None:
                request["response_format"] = _response_format(response_schema)
            resp = client.chat.completions.create(
                **request,
            )
            text = resp.choices[0].message.content
            _log_llm_call(
                model=model,
                base_url=str(client.base_url),
                messages=messages,
                response_text=text,
                usage=getattr(resp, "usage", None),
                attempt=attempt + 1,
                elapsed_s=time.time() - started,
                parser="openai_sdk",
                request_seed=request_seed, temperature=temperature,
                response_schema=response_schema,
            )
            return text
        except Exception as e:
            print(f"  LLM call attempt {attempt+1}/{max_retries} failed: {e}")
            _log_llm_call(
                model=model,
                base_url=str(client.base_url),
                messages=messages,
                response_text="",
                usage=None,
                attempt=attempt + 1,
                elapsed_s=time.time() - started,
                parser="error",
                error=str(e),
                request_seed=request_seed, temperature=temperature,
                response_schema=response_schema,
            )
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def _log_llm_call(
    *,
    model: str,
    base_url: str,
    messages,
    response_text: str,
    usage,
    attempt: int,
    elapsed_s: float,
    parser: str,
    error: str | None = None,
    temperature: float,
    request_seed: int | None = None,
    response_schema: dict | None = None,
) -> None:
    log_path = os.environ.get("ruler_core_LLM_CALL_LOG")
    if not log_path:
        return
    try:
        usage_dict = _usage_to_dict(usage)
        prompt_chars = sum(len(str(msg.get("content", ""))) for msg in messages or [])
        completion_chars = len(str(response_text or ""))
        record = {
            "timestamp": time.time(),
            "model": model,
            "base_host": _hostname(base_url),
            "endpoint": str(base_url),
            "attempt": int(attempt),
            "elapsed_s": float(elapsed_s),
            "parser": parser,
            "prompt_chars": int(prompt_chars),
            "completion_chars": int(completion_chars),
            "prompt_tokens": usage_dict.get("prompt_tokens"),
            "completion_tokens": usage_dict.get("completion_tokens"),
            "total_tokens": usage_dict.get("total_tokens"),
            "estimated_prompt_tokens": int(round(prompt_chars / 4.0)),
            "estimated_completion_tokens": int(round(completion_chars / 4.0)),
            "error": error,
            "request_seed": request_seed,
            "temperature": temperature,
        }
        if response_schema is not None:
            record["response_format"] = _response_format(response_schema)
        if os.environ.get("ruler_core_LLM_LOG_CONTENT", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            record["messages"] = list(messages or [])
            record["response_text"] = str(response_text or "")
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    except Exception as exc:
        print(f"  LLM call logging failed: {exc}")


def _usage_to_dict(usage) -> dict:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return dict(usage)
    data = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if value is not None:
            data[key] = value
    return data


def call_llm_json(
    prompt,
    system_prompt=None,
    model=DEFAULT_MODEL,
    max_retries=3,
    runtime: CodeOwnedLLMConfig | None = None,
    response_schema: dict | None = None,
):
    """Call LLM and parse JSON response. Returns list of dicts."""
    # System prompt for JSON output
    sys_msg = system_prompt or ""
    sys_msg += "\n\nIMPORTANT: Return valid JSON only. No markdown, no explanation, no code blocks."

    text = call_llm(
        prompt,
        system_prompt=sys_msg,
        model=model,
        max_retries=max_retries,
        runtime=runtime,
        response_schema=response_schema,
    )

    # Extract JSON from response (handle potential markdown code blocks)
    text = text.strip()
    if text.startswith("```"):
        # Remove markdown code block
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    data = _loads_json_relaxed(text)

    # Handle wrapped JSON (e.g. {"configurations": [...]})
    if isinstance(data, dict):
        # Look for the first list value
        for key in ["configurations", "proposals", "configs", "results"]:
            if key in data and isinstance(data[key], list):
                return data[key]
        # If there's only one key and it's a list, use it
        if len(data) == 1:
            val = list(data.values())[0]
            if isinstance(val, list):
                return val
        # Otherwise wrap single config
        return [data]

    return data


def call_llm_json_batch(
    prompts,
    *,
    system_prompt=None,
    model=DEFAULT_MODEL,
    max_retries=3,
    runtime: CodeOwnedLLMConfig | None = None,
):
    """Submit independent JSON prompts concurrently for server-side batching.

    OpenAI-compatible servers such as vLLM continuously batch concurrent HTTP
    requests. Results preserve prompt order and carry per-request errors so one
    malformed lane does not discard successful sibling lanes.
    """
    prompt_list = list(prompts)
    if not prompt_list:
        return []

    def invoke(prompt):
        try:
            response = call_llm_json(
                prompt,
                system_prompt=system_prompt,
                model=model,
                max_retries=max_retries,
                runtime=runtime,
            )
            return response, None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    workers = min(len(prompt_list), 8)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(invoke, prompt_list))


def _response_format(schema):
    return {
        "type": "json_schema",
        "json_schema": {"name": "controller_response", "strict": True, "schema": schema},
    }


def _json_root_starts(text):
    """Locate roots without treating an incomplete root's interior as an answer."""
    stack = []
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            if not stack:
                yield index
            stack.append(char)
        elif char in "]}" and stack:
            if (stack[-1], char) in (("[", "]"), ("{", "}")):
                stack.pop()


def _loads_json_relaxed(text):
    candidates = [
        text,
        _strip_json_trailing_commas(text),
        _strip_redundant_object_close_before_array(text),
        _strip_json_trailing_commas(
            _strip_redundant_object_close_before_array(text)
        ),
    ]
    original_error = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except JSONDecodeError as exc:
            if original_error is None:
                original_error = exc
    decoder = json.JSONDecoder()
    for variant in candidates:
        for start in _json_root_starts(variant):
            try:
                data, _ = decoder.raw_decode(variant[start:])
                return data
            except JSONDecodeError:
                continue
    raise original_error or JSONDecodeError("Could not parse JSON", text, 0)


def _strip_redundant_object_close_before_array(text):
    """Drop an impossible extra ``}`` immediately before an array closes.

    Some small local models occasionally emit ``...\"reason\":\"x\"}}]}``
    for an object contained in an array. The first brace has already closed the
    object, so the second brace conflicts with the open array. Repair only that
    stack-proven mismatch and leave all values untouched.
    """
    source = str(text)
    out = []
    stack = []
    in_string = False
    escape = False
    for index, ch in enumerate(source):
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            continue
        if ch in "[{":
            stack.append(ch)
            out.append(ch)
            continue
        if ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
                out.append(ch)
                continue
            next_index = index + 1
            while next_index < len(source) and source[next_index].isspace():
                next_index += 1
            if (
                stack
                and stack[-1] == "["
                and next_index < len(source)
                and source[next_index] == "]"
            ):
                continue
            out.append(ch)
            continue
        if ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()
            out.append(ch)
            continue
        out.append(ch)
    return "".join(out)


def _strip_json_trailing_commas(text):
    """Remove commas before ] or } while preserving commas inside strings."""
    source = str(text)
    out = []
    in_string = False
    escape = False
    for idx, ch in enumerate(source):
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            continue
        if ch == ",":
            nxt = idx + 1
            while nxt < len(source) and source[nxt].isspace():
                nxt += 1
            if nxt < len(source) and source[nxt] in "]}":
                continue
        out.append(ch)
    return "".join(out)
