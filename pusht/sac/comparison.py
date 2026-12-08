"""Compare frozen visual SAC with the saved original fixed-eight PushT results."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time

from pusht.artifacts import CHECKPOINTS_DIR, FROZEN_COMMIT, archived_bytes
from pusht.sac import pilot as sac
from pusht.diffusion.baseline import physical_state, states_match


ROOT = sac.ROOT
BASELINE = ROOT / "results" / "baseline"
FROZEN_REFERENCE = "results/robotics-recovery-confirmation"
TRAINING = ROOT / "results" / "visual-sac" / "training"
OUTPUT = ROOT / "results" / "visual-sac-comparison-repeat"
SCENES = tuple(range(170, 210))
DRAWS = (60000, 70000)
METRICS = ("success", "final_coverage", "peak_coverage", "movements")
BOOTSTRAP_SEED = 20261106
BOOTSTRAP_SAMPLES = 10_000


def read_json(path):
    return json.loads(path.read_bytes())


def read_reference():
    # Keep the shared confirmation manifests in their original checkout.
    sources = {
        name: archived_bytes(f"{FROZEN_REFERENCE}/{name}")
        for name in ("protocol.json", "eval-bindings.json", "evaluation.json")
    }
    fingerprints = {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    saved = json.loads(sources["evaluation.json"])
    assert saved["complete"] and saved["backbone_unchanged"]
    binding = json.loads(sources["eval-bindings.json"])
    assert binding["inputs"]["protocol_sha256"] == fingerprints["protocol.json"]
    protocol_data = json.loads(sources["protocol.json"])
    assert tuple(protocol_data["scenes"]) == SCENES and tuple(protocol_data["draw_offsets"]) == DRAWS
    assert protocol_data["max_steps"] == sac.MAX_MOVEMENTS
    pairs = {}
    for record in saved["records"]:
        if record["arm"] != "fixed8":
            continue
        trial = record["trial"]
        key = trial["scene"], trial["draw"]
        assert key not in pairs and trial["method"] == "fixed8"
        assert trial["execution"] == 8 and trial["horizon"] == 16
        assert record["head_digest"] == binding["original_head_digest"]
        assert record["eval_bindings_sha256"] == fingerprints["eval-bindings.json"]
        name = f"scene-{key[0]}-draw-{key[1]}-fixed8.trace.json.gz"
        path = BASELINE / name
        assert trial["trace"] == name and trial["trace_sha256"] == sac.fingerprint(path)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            trace = json.load(stream)
        assert (trace["scene"], trace["draw"], trace["method"]) == (*key, "fixed8")
        assert trace["initial"] == trial["initial"]
        coverage = [step["after"]["coverage"] for step in trace["steps"]]
        assert len(coverage) == trial["steps"] and coverage[-1] == trial["final_coverage"]
        assert trial["success"] == (coverage[-1] > .95)
        assert trial["success"] or len(coverage) == sac.MAX_MOVEMENTS
        pairs[key] = {"scene": key[0], "draw": key[1], "success": trial["success"],
                      "initial": trial["initial"], "movements": trial["steps"],
                      "final_coverage": coverage[-1], "peak_coverage": max(trial["initial"]["coverage"], *coverage)}
    assert set(pairs) == {(scene, draw) for scene in SCENES for draw in DRAWS}
    references = {scene: [pairs[scene, draw] for draw in DRAWS] for scene in SCENES}
    archived_fingerprints = {
        f"{FROZEN_COMMIT}:{FROZEN_REFERENCE}/{name}": digest for name, digest in fingerprints.items()
    }
    return references, protocol_data["packages"], archived_fingerprints


def evaluate_scene(model, env, scene, references):
    obs, _ = env.reset(seed=scene)
    initial = physical_state(env, env.previous)
    assert all(states_match(initial, row["initial"]) for row in references), f"Initial state mismatch: {scene}"
    steps = []
    started, inference = time.perf_counter(), 0.0
    for _ in range(sac.MAX_MOVEMENTS):
        tick = time.perf_counter()
        action, _ = model.predict(obs, deterministic=True)
        inference += time.perf_counter() - tick
        assert env.action_space.contains(action)
        obs, _, terminated, truncated, info = env.step(action)
        coverage = float(info["coverage"])
        steps.append({"action": action.tolist(), "coverage": coverage})
        if terminated or truncated:
            break
    assert bool(terminated) == (coverage > .95)
    assert terminated or (truncated and len(steps) == sac.MAX_MOVEMENTS)
    return {"scene": scene, "initial": initial, "success": bool(terminated), "truncated": bool(truncated),
            "movements": len(steps), "final_coverage": coverage,
            "peak_coverage": max(initial["coverage"], *(row["coverage"] for row in steps)),
            "wall_seconds": time.perf_counter() - started, "inference_seconds": inference, "steps": steps}


def summarize(rows, references):
    scenes = [row["scene"] for row in rows]
    controls = [attempt for scene in scenes for attempt in references[scene]]
    stats = {label: {"attempts": len(attempts), "successes": sum(row["success"] for row in attempts),
                     **{f"mean_{key}": mean(row[key] for row in attempts) for key in METRICS}}
             for label, attempts in (("visual_sac", rows), ("diffusion_fixed8", controls))}
    indices = sac.np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(scenes),
                                                                size=(BOOTSTRAP_SAMPLES, len(scenes)))
    paired = {}
    for key in METRICS:
        differences = sac.np.asarray([row[key] - mean(attempt[key] for attempt in references[row["scene"]])
                                      for row in rows])
        paired[key] = {"mean_difference": float(differences.mean()),
                       "scene_bootstrap_95_interval": sac.np.quantile(differences[indices].mean(axis=1),
                                                                     [.025, .975]).tolist()}
    return {"methods": stats, "paired_sac_minus_fixed8": paired,
            "episodes": [{**{key: value for key, value in row.items() if key != "steps"},
                          "diffusion_fixed8": [{k: v for k, v in attempt.items() if k != "initial"}
                                               for attempt in references[row["scene"]]]} for row in rows]}


def run(output, checkpoint_record=None, scenes=SCENES):
    deps = ROOT / "tmp" / "visual-sac-deps"
    if deps.is_dir():
        sys.path.insert(0, str(deps))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "visual-sac-matplotlib"))
    from stable_baselines3 import SAC

    if not scenes or len(set(scenes)) != len(scenes) or not set(scenes) <= set(SCENES):
        raise ValueError("Choose distinct comparison scenes from 170–209.")
    published_record = (TRAINING / "movements-100000.json").resolve()
    checkpoint_record = published_record if checkpoint_record is None else checkpoint_record.resolve()
    published = checkpoint_record == published_record
    previous = read_json(checkpoint_record)
    if published:
        assert previous["movements"] == 100_000 and previous["updates"] == 99_000
        checkpoint = ROOT / CHECKPOINTS_DIR / "visual-sac" / "movements-100000.zip"
    else:
        checkpoint = ROOT / previous["checkpoint"]
    assert sac.fingerprint(checkpoint) == previous["checkpoint_sha256"]
    assert version("stable-baselines3") == sac.SB3_VERSION and sac.torch.cuda.is_available()
    references, reference_packages, reference_fingerprints = read_reference()
    packages = {name: version(name) for name in ("torch", "numpy", "gym-pusht", "gymnasium", "pymunk",
                                                 "shapely", "opencv-python", "pygame")}
    assert all(reference_packages[name] == installed for name, installed in packages.items())
    paths = [Path(__file__).resolve(), Path(sac.__file__), ROOT / "pusht/diffusion/baseline.py",
             checkpoint_record.parent / "protocol.json", checkpoint_record, checkpoint]
    sha256 = {(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(): sac.fingerprint(path)
              for path in paths}
    sha256.update(reference_fingerprints)
    protocol = {"scenes": scenes, "diffusion_draw_offsets": DRAWS, "sac_attempts_per_scene": 1,
                "sac_inference": "deterministic, CUDA, frozen checkpoint", "sac_training_seed": sac.TRAIN_SEED,
                "sac_training_movements": previous["movements"],
                "movement_limit": sac.MAX_MOVEMENTS, "success": "true coverage > 0.95",
                "statistics": {"unit": "paired initial scene, average both fixed-eight draws first",
                               "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_samples": BOOTSTRAP_SAMPLES},
                "packages": {**packages, "stable-baselines3": sac.SB3_VERSION},
                "gpu": sac.torch.cuda.get_device_name(),
                "sha256": sha256}
    output.mkdir(parents=True, exist_ok=False)
    sac.write_json(output / "protocol.json", protocol)
    sac.torch.set_num_threads(4)
    model = SAC.load(checkpoint, device="cuda")
    rows = []
    with sac.make_env() as env, sac.torch.inference_mode():
        for scene in scenes:
            row = evaluate_scene(model, env, scene, references[scene])
            rows.append(row)
            print(f"Scene {scene} ({len(rows)}/{len(scenes)}): success={row['success']}, "
                  f"final coverage={row['final_coverage']:.2%}", flush=True)
    trace = output / "sac-traces.json.gz"
    with gzip.open(trace, "wt", encoding="utf-8") as stream:
        json.dump(rows, stream, allow_nan=False, separators=(",", ":"))
    result = {**summarize(rows, references), "protocol_sha256": sac.fingerprint(output / "protocol.json"),
              "trace_sha256": sac.fingerprint(trace)}
    sac.write_json(output / "summary.json", result)
    print(json.dumps(result["methods"], indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
