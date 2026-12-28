"""CLI entrypoint for batch workout image generation."""

import argparse
from app import db, manifest, pipeline
from app.config import DEFAULT_IMAGES_PER_EXERCISE


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate workout images from MongoDB exercises.")
    parser.add_argument("--limit", type=int, default=2, help="Number of exercises to generate.")
    parser.add_argument(
        "--poses",
        type=int,
        default=DEFAULT_IMAGES_PER_EXERCISE,
        help="Number of sequential pose images per exercise folder (2-4).",
    )
    parser.add_argument(
        "--exercise-id",
        action="append",
        dest="exercise_ids",
        help="Specific exerciseId to generate (can be passed multiple times).",
    )
    parser.add_argument("--style-notes", type=str, default="", help="Extra global style notes.")
    parser.add_argument("--no-mongo-sync", action="store_true", help="Skip updating MongoDB URLs.")
    args = parser.parse_args()

    if args.exercise_ids:
        exercises = []
        for ex_id in args.exercise_ids:
            doc = db.get_exercise(ex_id)
            if not doc:
                print(f"[WARN] exerciseId '{ex_id}' not found in MongoDB; skipping.")
            else:
                exercises.append(doc)
    else:
        existing = manifest.generated_exercise_ids()
        exercises = db.pick_next_exercises(exclude_ids=existing, limit=args.limit)

    if not exercises:
        print("No matching exercises left to generate.")
        return

    print(f"Generating {args.poses} image(s) per folder for {len(exercises)} exercise(s)...")
    for idx, ex in enumerate(exercises, start=1):
        ex_id = ex["exerciseId"]
        print(
            f"[{idx}/{len(exercises)}] {ex_id} ({ex.get('name')}, "
            f"equipment={ex.get('equipment')}, primary={ex.get('primaryMuscles')})..."
        )
        entry = pipeline.generate_for_exercise(
            ex,
            num_poses=args.poses,
            style_notes=args.style_notes,
            sync_mongo=not args.no_mongo_sync,
        )
        saved = [p["file"] for p in entry["poses"].values()]
        print(f"  -> Saved {', '.join(saved)}")
    print("Done.")


if __name__ == "__main__":
    main()
