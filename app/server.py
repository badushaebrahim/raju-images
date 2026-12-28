"""FastAPI server for evaluating, searching, regenerating, and pushing workout images."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import threading
from typing import Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import db, git_sync, manifest, pipeline, prompt_builder
from app.config import DEFAULT_CFG, DEFAULT_IMAGES_PER_EXERCISE, DEFAULT_STEPS, IMAGES_DIR, STATIC_DIR

app = FastAPI(title="Raju Workout Images Studio", version="2.0.0")

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_executor = ThreadPoolExecutor(max_workers=1)
_job_lock = threading.Lock()
_job_state: dict[str, Any] = {
    "running": False,
    "mode": "",
    "total": 0,
    "completed": 0,
    "current_exercise": "",
    "last_error": "",
    "updated_at": "",
}


def _set_job(**kwargs: Any) -> None:
    with _job_lock:
        _job_state.update(kwargs)
        _job_state["updated_at"] = datetime.now(timezone.utc).isoformat()


class BatchRequest(BaseModel):
    limit: int = Field(default=2, ge=1, le=200)
    num_poses: int = Field(default=DEFAULT_IMAGES_PER_EXERCISE, ge=2, le=4)
    style_notes: str = ""
    sync_mongo: bool = True


class RegenerateRequest(BaseModel):
    poses: list[int] = Field(default_factory=lambda: [1, 2, 3])
    name: str | None = None
    category: str | None = None
    equipment: str | None = None
    primaryMuscles: list[str] | None = None
    secondaryMuscles: list[str] | None = None
    instructions: list[str] | None = None
    pose_prompts: dict[str, str] = Field(default_factory=dict)
    seeds: dict[str, int] = Field(default_factory=dict)
    steps: int = Field(default=DEFAULT_STEPS, ge=1, le=30)
    guidance_scale: float = Field(default=DEFAULT_CFG, ge=0.0, le=10.0)
    style_notes: str = ""
    recompute_from_ollama: bool = False
    sync_mongo: bool = True


class PreviewPromptsRequest(BaseModel):
    num_poses: int = Field(default=DEFAULT_IMAGES_PER_EXERCISE, ge=2, le=4)
    name: str | None = None
    category: str | None = None
    equipment: str | None = None
    primaryMuscles: list[str] | None = None
    secondaryMuscles: list[str] | None = None
    instructions: list[str] | None = None
    style_notes: str = ""


class GitPushRequest(BaseModel):
    message: str = "chore: update generated workout images"
    verify_cdn: bool = True


def _merge_exercise(doc: dict[str, Any], m_entries: dict[str, Any]) -> dict[str, Any]:
    ex_id = doc["exerciseId"]
    pose_indices = pipeline.list_pose_files(ex_id)
    return {
        **doc,
        "generated": len(pose_indices) > 0,
        "pose_indices": pose_indices,
        "manifest": m_entries.get(ex_id),
    }


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/images/{exercise_id}/{filename}")
def serve_exercise_image(exercise_id: str, filename: str):
    for part in (exercise_id, filename):
        if "/" in part or "\\" in part or ".." in part:
            raise HTTPException(status_code=400, detail="Invalid path")
    path = (IMAGES_DIR / exercise_id / filename).resolve()
    if not path.is_relative_to(IMAGES_DIR.resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return Response(
        content=path.read_bytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/health")
def health():
    return {"ok": True, "git": git_sync.git_status(), "job": _job_state}


@app.get("/api/jobs")
def job_status():
    with _job_lock:
        return dict(_job_state)


@app.get("/api/exercises")
def get_exercises(
    search: str = Query(default=""),
    filter_mode: str = Query(default="generated"),
    limit: int = Query(default=40, ge=1, le=200),
    skip: int = Query(default=0, ge=0),
):
    m_data = manifest.load_manifest()["exercises"]
    gen_ids = sorted(m_data.keys())

    if filter_mode == "generated":
        if search.strip():
            q = search.strip().lower()
            matched_ids = [
                eid
                for eid in gen_ids
                if q in eid.lower() or q in str(m_data[eid].get("name", "")).lower()
            ]
        else:
            matched_ids = gen_ids
        total = len(matched_ids)
        page_ids = matched_ids[skip : skip + limit]
        docs, _ = db.list_exercises(exercise_ids=page_ids, limit=len(page_ids) or 1)
        by_id = {d["exerciseId"]: d for d in docs}
        ordered = [_merge_exercise(by_id[eid], m_data) for eid in page_ids if eid in by_id]
        return {"items": ordered, "total": total, "generated_count": len(gen_ids)}

    docs, total = db.list_exercises(search=search, limit=limit, skip=skip)
    items = [_merge_exercise(d, m_data) for d in docs]
    return {"items": items, "total": total, "generated_count": len(gen_ids)}


@app.get("/api/exercises/{exercise_id}")
def get_exercise_detail(exercise_id: str):
    doc = db.get_exercise(exercise_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Exercise not found")
    m_data = manifest.load_manifest()["exercises"]
    return _merge_exercise(doc, m_data)


def _run_batch_job(limit: int, num_poses: int, style_notes: str, sync_mongo: bool) -> None:
    try:
        existing = manifest.generated_exercise_ids()
        exercises = db.pick_next_exercises(exclude_ids=existing, limit=limit)
        _set_job(total=len(exercises), completed=0, last_error="")
        for idx, ex in enumerate(exercises):
            ex_id = ex["exerciseId"]
            _set_job(current_exercise=ex_id)
            pipeline.generate_for_exercise(
                ex,
                num_poses=num_poses,
                style_notes=style_notes,
                sync_mongo=sync_mongo,
            )
            _set_job(completed=idx + 1)
    except Exception as exc:
        _set_job(last_error=str(exc))
    finally:
        _set_job(running=False, current_exercise="")


@app.post("/api/generate-batch")
def trigger_batch(req: BatchRequest):
    with _job_lock:
        if _job_state["running"]:
            raise HTTPException(status_code=409, detail="A generation job is already running")
        _job_state.update(
            {
                "running": True,
                "mode": "batch",
                "total": req.limit,
                "completed": 0,
                "current_exercise": "starting...",
                "last_error": "",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    _executor.submit(_run_batch_job, req.limit, req.num_poses, req.style_notes, req.sync_mongo)
    return {"started": True, "limit": req.limit, "num_poses": req.num_poses}


@app.post("/api/exercises/{exercise_id}/preview-prompts")
def preview_prompts(exercise_id: str, req: PreviewPromptsRequest):
    doc = db.get_exercise(exercise_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Exercise not found")
    custom_ctx = {
        k: v
        for k, v in {
            "name": req.name,
            "category": req.category,
            "equipment": req.equipment,
            "primaryMuscles": req.primaryMuscles,
            "secondaryMuscles": req.secondaryMuscles,
            "instructions": req.instructions,
        }.items()
        if v is not None
    }
    ctx = {**doc, **custom_ctx}
    drafted = prompt_builder.generate_pose_prompts(
        exercise=ctx,
        num_poses=req.num_poses,
        style_notes=req.style_notes,
        unload_after=True,
    )
    return {
        "exerciseId": exercise_id,
        "prompts": [
            {"pose": idx + 1, "scene": item["scene"], "prompt": item["prompt"]}
            for idx, item in enumerate(drafted)
        ],
    }


@app.post("/api/exercises/{exercise_id}/regenerate")
def regenerate_exercise(exercise_id: str, req: RegenerateRequest):
    with _job_lock:
        if _job_state["running"]:
            raise HTTPException(status_code=409, detail="Another generation job is currently running")
        _job_state.update(
            {
                "running": True,
                "mode": "regenerate",
                "total": len(req.poses),
                "completed": 0,
                "current_exercise": exercise_id,
                "last_error": "",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    try:
        poses = [p for p in req.poses if 1 <= p <= 4]
        if not poses:
            raise HTTPException(status_code=400, detail="poses must contain indices between 1 and 4")
        custom_ctx = {
            k: v
            for k, v in {
                "name": req.name,
                "category": req.category,
                "equipment": req.equipment,
                "primaryMuscles": req.primaryMuscles,
                "secondaryMuscles": req.secondaryMuscles,
                "instructions": req.instructions,
            }.items()
            if v is not None
        }
        entry = pipeline.regenerate_exercise_poses(
            exercise_id=exercise_id,
            poses_to_regen=poses,
            custom_context=custom_ctx,
            pose_prompts_override=req.pose_prompts,
            seeds_override=req.seeds,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            style_notes=req.style_notes,
            recompute_from_ollama=req.recompute_from_ollama,
            sync_mongo=req.sync_mongo,
        )
        _set_job(completed=len(poses))
        doc = db.get_exercise(exercise_id)
        return _merge_exercise(doc, {exercise_id: entry})
    except ValueError as exc:
        _set_job(last_error=str(exc))
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        _set_job(last_error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _set_job(running=False, current_exercise="")


@app.get("/api/git/status")
def get_git_status():
    return git_sync.git_status()


@app.post("/api/git/push")
def git_push(req: GitPushRequest):
    result = git_sync.commit_and_push(message=req.message)
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail=result)

    if req.verify_cdn:
        m_data = manifest.load_manifest()["exercises"]
        sample_urls = []
        for entry in list(m_data.values())[:5]:
            for pose in entry.get("poses", {}).values():
                if pose.get("cdn_url"):
                    sample_urls.append(pose["cdn_url"])
        result["cdn_checks"] = git_sync.check_cdn_urls(sample_urls)
    return result
