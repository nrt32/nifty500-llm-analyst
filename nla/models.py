"""Live list of free OpenCode chat models, with a saved copy for when the endpoint is down."""

import json
import sys
from datetime import datetime, timezone

import requests

from nla.config import OPENCODE_BASE_URL, REFERENCE_DIR

FREE_MODELS_JSON = REFERENCE_DIR / "opencode_free_models.json"

_cached: list[str] | None = None


def _is_free_chat(model: dict) -> bool:
    price = (model.get("cost") or {}).get("text") or {}
    return (
        model.get("type") == "chat"
        and "text" in (model.get("modalities") or {}).get("output", [])
        and (price.get("input") or {}).get("price") == 0
        and (price.get("output") or {}).get("price") == 0
    )


def fetch_free_models() -> list[str]:
    resp = requests.get(f"{OPENCODE_BASE_URL}/models", timeout=30)
    resp.raise_for_status()
    free = [m for m in resp.json()["data"] if _is_free_chat(m)]
    free.sort(key=lambda m: str(m.get("release_date") or ""), reverse=True)
    return [str(m["id"]) for m in free]


def load_saved() -> list[str]:
    try:
        return list(json.loads(FREE_MODELS_JSON.read_text(encoding="utf-8"))["models"])
    except (OSError, ValueError, KeyError):
        return []


def free_models() -> list[str]:
    """Newest first. Refreshes the saved copy when the list changes; falls back to it on failure."""
    global _cached
    if _cached is not None:
        return _cached
    saved = load_saved()
    try:
        live = fetch_free_models()
    except Exception as exc:
        print(f"free model list unavailable, using saved copy: {exc}", file=sys.stderr)
        live = []
    if live and live != saved:
        payload = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": live}
        FREE_MODELS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _cached = live or saved
    return _cached


if __name__ == "__main__":
    print("\n".join(free_models()))
