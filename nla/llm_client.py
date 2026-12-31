import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import requests

from nla.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_PROVIDER,
    MODEL,
    OPENCODE_API_KEY,
    OPENCODE_BASE_URL,
)
from nla.models import free_models

GEMINI_FALLBACK_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

RETRY_STATUSES = {429, 500, 502, 503, 504}
RETRY_WAIT_SEC = 30
MAX_CLI_MODELS = 3
MAX_CONSECUTIVE_FAILURES = 3

# The packet contains untrusted news headlines, so the OpenCode agent gets no tools at all.
OPENCODE_CONFIG = {
    "$schema": "https://opencode.ai/config.json",
    "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
}
CLI_ENV_KEYS = ("PATH", "HOME", "LANG", "TMPDIR", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")

# Set once OpenCode reports the free quota is used up: it covers every free model, so stop asking.
_free_quota_exhausted = False
# After several total failures in a row, fail fast so the weekly job finishes inside its timeout.
_consecutive_failures = 0
# (provider function name, model) behind the most recent answer. Pass it back as `only` to reuse that exact model.
last_model: tuple[str, str] | None = None


class LLMUnavailable(Exception):
    pass


class UnusableAnswer(LLMUnavailable):
    """The model replied, but not in the required format."""


def model_chain() -> list[tuple[str, str]]:
    """Every (provider, model) worth trying, in order, for use as `only`."""
    chain: list[tuple[str, str]] = []
    if LLM_PROVIDER == "opencode":
        if MODEL and OPENCODE_API_KEY:
            chain.append(("_call_opencode_api", MODEL))
    if GEMINI_API_KEY:
        chain += [("_call_gemini", m) for m in dict.fromkeys([GEMINI_MODEL, *GEMINI_FALLBACK_MODELS])]
    # Last, because the free tier is usually refused on shared servers and its models change often.
    if LLM_PROVIDER == "opencode" and shutil.which("opencode") and not _free_quota_exhausted:
        chain += [("_call_opencode_cli", m) for m in free_models()[:MAX_CLI_MODELS]]
    return chain


def _answered(provider: str, model: str) -> None:
    global last_model
    last_model = (provider, model)
    print(f"llm: answered by {model}", file=sys.stderr, flush=True)


def _redact(text: str) -> str:
    for secret in (GEMINI_API_KEY, OPENCODE_API_KEY):
        if secret:
            text = text.replace(secret, "***")
    return re.sub(r"([?&]key=)[^&\s]+", r"\1***", text)


def _post(url: str, headers: dict, body: dict, timeout: int) -> requests.Response:
    """POST, retrying once after a rate limit or server error."""
    resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    if resp.status_code in RETRY_STATUSES:
        time.sleep(RETRY_WAIT_SEC)
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    return resp


def _call_opencode_api(prompt: str, timeout: int = 60, models: list[str] | None = None) -> str:
    """Direct API call. Only for a paid model chosen explicitly: OpenCode's free tier requires its own client."""
    if not MODEL:
        raise LLMUnavailable("NLA_MODEL not set (free models go through the OpenCode CLI)")
    if not OPENCODE_API_KEY:
        raise LLMUnavailable("OPENCODE_API_KEY not set")
    resp = _post(
        f"{OPENCODE_BASE_URL}/chat/completions",
        {"Content-Type": "application/json", "Authorization": f"Bearer {OPENCODE_API_KEY}"},
        {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2},
        timeout,
    )
    if resp.status_code >= 400:
        raise LLMUnavailable(f"{MODEL} {resp.status_code}: {resp.text[:200]}")
    text = str(resp.json()["choices"][0]["message"]["content"] or "")
    _answered("_call_opencode_api", MODEL)
    return text


def _parse_cli_events(stdout: str) -> tuple[str, str]:
    """Return (text, error) from `opencode run --format json` output."""
    text: list[str] = []
    error = ""
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "text":
            text.append(str(event.get("part", {}).get("text", "")))
        elif event.get("type") == "error":
            detail = event.get("error") or {}
            error = f"{detail.get('type', 'error')}: {detail.get('message', '')}"
    return "".join(text), error


def _call_opencode_cli(prompt: str, timeout: int = 120, models: list[str] | None = None) -> str:
    """Free models through the real OpenCode client, which the free tier requires."""
    global _free_quota_exhausted
    if _free_quota_exhausted:
        raise LLMUnavailable("free usage limit already reached in this run")
    binary = shutil.which("opencode")
    if not binary:
        raise LLMUnavailable("opencode CLI not installed")
    env = {k: os.environ[k] for k in CLI_ENV_KEYS if k in os.environ}
    if OPENCODE_API_KEY:
        env["OPENCODE_API_KEY"] = OPENCODE_API_KEY
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="nla-opencode-") as workdir:
        with open(os.path.join(workdir, "opencode.json"), "w", encoding="utf-8") as fh:
            json.dump(OPENCODE_CONFIG, fh)
        for model in models or free_models()[:MAX_CLI_MODELS]:
            cmd = [binary, "run", "--standalone", "--archived", "--format", "json", "-m", f"opencode/{model}", prompt]
            try:
                proc = subprocess.run(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                errors.append(f"{model}: timed out after {timeout}s")
                continue
            text, error = _parse_cli_events(proc.stdout)
            if text.strip() and not error:
                _answered("_call_opencode_cli", model)
                return text
            errors.append(f"{model}: {error or proc.stderr.strip()[-200:] or 'empty response'}")
            if "free-limit" in error or "Free usage limit" in error:
                _free_quota_exhausted = True
                break
    raise LLMUnavailable("; ".join(errors) or "no free OpenCode models listed")


def _call_gemini(prompt: str, timeout: int = 120, models: list[str] | None = None, schema: dict | None = None) -> str:
    if not GEMINI_API_KEY:
        raise LLMUnavailable("GEMINI_API_KEY not set")
    generation: dict = {"temperature": 0.2}
    if schema:
        generation |= {"responseMimeType": "application/json", "responseSchema": schema}
    errors: list[str] = []
    for model in models or dict.fromkeys([GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]):
        try:
            # Key goes in a header, never the URL: request errors quote the URL and end up in public reports.
            resp = _post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY},
                {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": generation},
                timeout,
            )
            if resp.status_code >= 400:
                errors.append(f"{model} {resp.status_code}: {' '.join(resp.text.split())[:600]}")
                continue
            parts = resp.json()["candidates"][0]["content"]["parts"]
            text = "".join(str(p.get("text", "")) for p in parts)
            if text.strip():
                _answered("_call_gemini", model)
                return text
            errors.append(f"{model}: empty response")
        except Exception as exc:
            errors.append(f"{model}: {exc!r}"[:200])
    raise LLMUnavailable("; ".join(errors))


def complete(prompt: str, accept=None, only: tuple[str, str] | None = None, schema: dict | None = None) -> str:
    """Return the first usable answer. `accept(text)` can reject an answer so the next provider is tried.

    `only` restricts the call to one (provider, model), as recorded in `last_model`.
    """
    global _consecutive_failures
    if not only and _consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
        raise LLMUnavailable(f"skipped: {_consecutive_failures} calls in a row already failed")
    providers = {
        "opencode": [_call_opencode_api, _call_opencode_cli, _call_gemini],
        "gemini": [_call_gemini],
    }
    calls = [(fn, {}) for fn in providers.get(LLM_PROVIDER, providers["gemini"])]
    if only:
        calls = [(globals()[only[0]], {"models": [only[1]]})]
    errors: list[str] = []
    unusable = False
    for fn, kwargs in calls:
        name = fn.__name__.removeprefix("_call_")
        if schema and fn is _call_gemini:
            kwargs = {**kwargs, "schema": schema}
        try:
            text = fn(prompt, **kwargs).strip()
            if text and (accept is None or accept(text)):
                _consecutive_failures = 0
                return text
            unusable = bool(text)
            errors.append(f"{name}: {'unusable' if text else 'empty'} response")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    _consecutive_failures += 1
    message = _redact(" | ".join(errors))
    print(f"llm unavailable: {message}", file=sys.stderr, flush=True)
    raise (UnusableAnswer if only and unusable else LLMUnavailable)(message)


def available() -> bool:
    return True


def extract_json(text: str) -> dict | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def main(argv: list[str] | None = None) -> int:
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Reply with exactly: OK"
    try:
        print(complete(prompt))
        return 0
    except LLMUnavailable:
        return 2


if __name__ == "__main__":
    sys.exit(main())
