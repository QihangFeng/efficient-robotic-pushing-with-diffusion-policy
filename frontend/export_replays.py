"""Export the matched PushT evaluation attempts for browser replay."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


FRONTEND = Path(__file__).resolve().parent
EVALUATION = FRONTEND.parent / "results" / "robotics-recovery-confirmation" / "evaluation"
REPLAY_DIR = FRONTEND / "public" / "replays"
INDEX_FILE = FRONTEND / "src" / "data" / "replay-index.json"
SCENES = range(170, 210)
DRAWS = (60000, 70000)
EXAMPLES = {(173, 60000): "gained", (177, 70000): "lost"}
OUTCOMES = {
    (False, True): "gained",
    (True, False): "lost",
    (True, True): "both",
    (False, False): "neither",
}
COVERAGE_TOLERANCE = 1e-12

# PushT uses a square workspace and a fixed T-shaped goal at 45 degrees.
# These are world coordinates from gym-pusht 0.1.5, before image resizing.
TEE = ((-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30))
TRACE_VERTEX_ORDER = (0, 1, 2, 7, 6, 3, 4, 5)
ARENA = {"size": 512, "pusherRadius": 15, "blockOutline": TEE, "target": (256, 256, 45)}
DECISION_KINDS = {"extend", "trim", "interrupt"}


def frame(state: dict, path: Path, movement: int) -> dict:
    x, y = state["block_pos"]
    angle = state["block_angle"]
    cosine, sine = math.cos(angle), math.sin(angle)
    projected = []
    for index in TRACE_VERTEX_ORDER:
        local_x, local_y = TEE[index]
        projected.append((x + cosine * local_x - sine * local_y, y + sine * local_x + cosine * local_y))

    # Confirm that the renderer's rigid transform matches the recorded geometry.
    vertices = state["block_vertices"]
    if len(vertices) != len(projected) or any(
        math.dist(actual, expected) > 1e-7 for actual, expected in zip(vertices, projected)
    ):
        raise ValueError(f"Block geometry differs at movement {movement}: {path}")

    return {
        "pusher": [round(value, 4) for value in state["pusher_pos"]],
        "block": [round(x, 4), round(y, 4), round(math.degrees(angle) % 360, 4)],
        "coverage": state["coverage"],
    }


def read_run(folder: str, method: str, scene: int, draw: int) -> tuple[dict, dict]:
    path = EVALUATION / folder / f"scene-{scene}-draw-{draw}-{method}.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    trace_path = path.with_suffix(".trace.json.gz")
    compressed = trace_path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != run["trace_sha256"]:
        raise ValueError(f"Trace hash differs from attempt record: {path}")
    trace = json.loads(gzip.decompress(compressed))

    identity = (scene, draw, method)
    if any(tuple(record[key] for key in ("scene", "draw", "method")) != identity for record in (run, trace)):
        raise ValueError(f"Attempt identity differs: {path}")

    steps = trace["steps"]
    predictions = [step["step"] for step in steps if step["new_prediction"]]
    events = run.get("events", [])
    if (
        not steps
        or [step["step"] for step in steps] != list(range(1, run["steps"] + 1))
        or len(predictions) != run["model_queries"]
        or trace["initial"] != run["initial"]
        or not math.isclose(
            steps[-1]["after"]["coverage"], run["final_coverage"], rel_tol=0, abs_tol=COVERAGE_TOLERANCE
        )
        or run["success"] != (steps[-1]["after"]["coverage"] > 0.95)
        or any(event["kind"] not in DECISION_KINDS or not 1 <= event["step"] <= len(steps) for event in events)
    ):
        raise ValueError(f"Trace and attempt record disagree: {path}")

    frames = [frame(trace["initial"], path, 0)]
    frames.extend(frame(step["after"], path, step["step"]) for step in steps)
    replay = {
        "success": run["success"],
        "frames": frames,
        "predictionSteps": predictions,
        "decisions": [{"movement": event["step"], "kind": event["kind"]} for event in events],
    }
    return run, replay


def matched_start(baseline: dict, adaptive: dict) -> bool:
    baseline_state = baseline["initial"].copy()
    adaptive_state = adaptive["initial"].copy()
    # The saved evaluation allows roundoff only in simulator coverage.
    same_coverage = math.isclose(
        baseline_state.pop("coverage"), adaptive_state.pop("coverage"), rel_tol=0, abs_tol=COVERAGE_TOLERANCE
    )
    return same_coverage and baseline_state == adaptive_state and baseline["prediction_seed"] == adaptive["prediction_seed"]


def encode(data: dict) -> str:
    return json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"


def export() -> dict[Path, str]:
    assets = {}
    summaries = []
    for scene in SCENES:
        for draw in DRAWS:
            baseline_run, baseline = read_run("fixed8", "fixed8", scene, draw)
            adaptive_run, adaptive = read_run("recovery12", "adaptive12", scene, draw)
            if not matched_start(baseline_run, adaptive_run):
                raise ValueError(f"Expected a matched start for scene {scene}, draw {draw}")

            outcome = OUTCOMES[(baseline["success"], adaptive["success"])]
            featured = (scene, draw) in EXAMPLES
            if featured and outcome != EXAMPLES[scene, draw]:
                raise ValueError(f"Featured outcome differs for scene {scene}, draw {draw}")

            summaries.append({"scene": scene, "draw": draw, "outcome": outcome, "featured": featured})
            assets[REPLAY_DIR / f"scene-{scene}-draw-{draw}.json"] = encode({
                "scene": scene,
                "draw": draw,
                "baseline": baseline,
                "adaptive": adaptive,
            })

    assets[INDEX_FILE] = encode({"arena": ARENA, "cases": summaries})
    return assets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the generated files against the saved attempts.")
    args = parser.parse_args()
    assets = export()
    for path, data in assets.items():
        if path.is_file() and path.read_text(encoding="utf-8") == data:
            continue
        if args.check:
            parser.exit(1, f"Replay data differs at {path}. Run npm run replays to regenerate it.\n")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8", newline="\n")

    action = "Verified" if args.check else "Prepared"
    print(f"{action} {len(assets) - 1} matched replay pairs.")


if __name__ == "__main__":
    main()
