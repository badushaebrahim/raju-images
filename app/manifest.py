"""Local JSON manifest tracking generated images, prompts, and seeds."""

import json
import threading
from datetime import datetime, timezone
from typing import Any

from app.config import MANIFEST_PATH, METADATA_DIR

_lock = threading.Lock()


def load_manifest() -> dict[str, Any]:
    """Load the manifest dictionary from disk."""
    with _lock:
        if not MANIFEST_PATH.exists():
            return {"exercises": {}}
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if "exercises" not in data:
            data["exercises"] = {}
        return data


def save_manifest(data: dict[str, Any]) -> None:
    """Atomically write the manifest dictionary to disk."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = MANIFEST_PATH.with_suffix(".tmp")
    with _lock:
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        tmp_path.replace(MANIFEST_PATH)


def get_entry(exercise_id: str) -> dict[str, Any] | None:
    """Return manifest metadata for a given exerciseId."""
    return load_manifest()["exercises"].get(exercise_id)


def upsert_entry(exercise_id: str, entry: dict[str, Any]) -> None:
    """Save or update manifest metadata for a given exerciseId."""
    data = load_manifest()
    entry["updated_at"] = datetime.now(timezone.utc).isoformat()
    data["exercises"][exercise_id] = entry
    save_manifest(data)


def generated_exercise_ids() -> set[str]:
    """Return the set of exerciseIds that already have generated images."""
    data = load_manifest()
    return set(data["exercises"].keys())
