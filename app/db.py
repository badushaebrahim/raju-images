"""MongoDB access helpers for sample-workout-images.exercises."""

from datetime import datetime, timezone
from typing import Any
from pymongo import MongoClient, ASCENDING

from app.config import MONGO_URI, MONGO_DB, MONGO_COLLECTION

_client: MongoClient | None = None


def get_collection():
    """Return the exercises MongoDB collection."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI)
    return _client[MONGO_DB][MONGO_COLLECTION]


def _serialize_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert a MongoDB exercise document to a JSON-safe dict with full context."""
    return {
        "exerciseId": doc.get("exerciseId", ""),
        "name": doc.get("name", ""),
        "category": doc.get("category", ""),
        "bodyPart": doc.get("bodyPart", ""),
        "equipment": doc.get("equipment", ""),
        "targetMuscle": doc.get("targetMuscle", ""),
        "primaryMuscles": doc.get("primaryMuscles") or [],
        "secondaryMuscles": doc.get("secondaryMuscles") or [],
        "musclesTrained": doc.get("musclesTrained") or [],
        "instructions": doc.get("instructions") or [],
        "level": doc.get("level", ""),
        "difficulty": doc.get("difficulty", ""),
        "imageUrl": doc.get("imageUrl", ""),
        "imageUrls": doc.get("imageUrls") or [],
        "images": doc.get("images") or [],
    }


def get_exercise(exercise_id: str) -> dict[str, Any] | None:
    """Fetch a single exercise document by exerciseId."""
    doc = get_collection().find_one({"exerciseId": exercise_id})
    return _serialize_doc(doc) if doc else None


def list_exercises(
    search: str = "",
    limit: int = 40,
    skip: int = 0,
    exercise_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Query exercises by optional exerciseId or name substring, or explicit ID list."""
    query: dict[str, Any] = {}
    if exercise_ids is not None:
        query["exerciseId"] = {"$in": exercise_ids}
    elif search.strip():
        q = search.strip()
        query["$or"] = [
            {"exerciseId": {"$regex": q, "$options": "i"}},
            {"name": {"$regex": q, "$options": "i"}},
        ]

    col = get_collection()
    total = col.count_documents(query)
    cursor = (
        col.find(query)
        .sort("_id", ASCENDING)
        .skip(max(0, skip))
        .limit(max(1, min(limit, 200)))
    )
    return [_serialize_doc(d) for d in cursor], total


def pick_next_exercises(exclude_ids: set[str], limit: int = 2) -> list[dict[str, Any]]:
    """Pick the next N exercises that have instructions and aren't excluded."""
    query: dict[str, Any] = {
        "instructions.0": {"$exists": True},
    }
    if exclude_ids:
        query["exerciseId"] = {"$nin": list(exclude_ids)}

    cursor = get_collection().find(query).sort("_id", ASCENDING).limit(limit)
    return [_serialize_doc(d) for d in cursor]


def update_exercise_images(exercise_id: str, urls: list[str]) -> bool:
    """Update imageUrl, imageUrls, and images in MongoDB for an exerciseId."""
    if not urls:
        return False
    res = get_collection().update_one(
        {"exerciseId": exercise_id},
        {
            "$set": {
                "imageUrl": urls[0],
                "imageUrls": urls,
                "images": urls,
                "updatedAt": datetime.now(timezone.utc),
            }
        },
    )
    return res.matched_count > 0
