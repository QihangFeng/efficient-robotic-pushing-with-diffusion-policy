"""Shared Diffusion Policy rollout and matched ablation commands."""

from importlib.metadata import version
from pathlib import Path
from statistics import mean

from .artifacts import (
    PUBLISHED_TAIL, bind_run, locked_run, read_json, sha256, write_json,
)
from .legacy import experiment_module


CONTROLLERS = {"fixed-eight": "fixed8", "adaptive": "adaptive12"}
CONDITIONS = (
    ("original", "fixed-eight"), ("original", "adaptive"),
    ("fine-tuned", "fixed-eight"), ("fine-tuned", "adaptive"),
)
ABLATION_SCENES = tuple(range(170, 210))
ABLATION_DRAWS = (60000, 70000)
METRICS = ("success", "final_coverage", "model_queries", "wall_seconds")
PAIRED_CONDITIONS = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2))


def schedule(scenes, draws, conditions):
    """Rotate condition order across scene/draw pairs."""
    for index, (scene, draw) in enumerate((s, d) for s in scenes for d in draws):
        offset = index % len(conditions)
        for policy, controller in conditions[offset:] + conditions[:offset]:
            yield {"scene": scene, "draw": draw, "policy": policy, "controller": controller,
                   "directory": f"{policy}-{controller}"}


def model_files(model_dir, download):
    feasibility = experiment_module("feasibility")

    config = model_dir / "config.json"
    weights = model_dir / "model.safetensors"
    if download and not (config.is_file() and weights.is_file()):
        from huggingface_hub import snapshot_download

        snapshot_download(feasibility.MODEL_ID, revision=feasibility.MODEL_REVISION, token=False,
                          local_dir=model_dir, allow_patterns=["config.json", "model.safetensors"])
    if not (config.is_file() and weights.is_file()):
        raise ValueError(f"Pretrained model files are missing from {model_dir}. Use --download.")
    digest = sha256(weights)
    if digest != feasibility.WEIGHTS_SHA256:
        raise ValueError(f"Expected the pinned Diffusion Policy weights at {weights}.")
    return {"config_sha256": sha256(config), "weights_sha256": digest}


def checkpoint_digest(path):
    if not path.is_file():
        raise ValueError(f"Fine-tuned weights are missing: {path}. Run fine-tune or pass --checkpoint.")
    digest = sha256(path)
    if path.resolve() == PUBLISHED_TAIL.resolve():
        expected = read_json(Path("results/recovery-pilot/training.json"))["final_head"]["sha256"]
        if digest != expected:
            raise ValueError(f"The published fine-tuned checkpoint hash differs: {path}")
    return digest


def compare(records, scenes, draws):
    import numpy as np

    lookup = {(row["scene"], row["draw"], row["policy"], row["controller"]): row["trial"]
              for row in records}
    rng = np.random.default_rng(20261103)
    indices = rng.integers(0, len(scenes), size=(10_000, len(scenes)))
    comparisons = []
    for treatment, reference in PAIRED_CONDITIONS:
        method, baseline = CONDITIONS[treatment], CONDITIONS[reference]
        differences, gained, lost = {}, [], []
        for key in METRICS:
            values = []
            for scene in scenes:
                deltas = []
                for draw in draws:
                    new = lookup[scene, draw, *method][key]
                    old = lookup[scene, draw, *baseline][key]
                    delta = float(new) - float(old)
                    deltas.append(delta)
                    if key == "success" and delta:
                        (gained if delta > 0 else lost).append({"scene": scene, "draw": draw})
                values.append(mean(deltas))
            samples = np.asarray(values)[indices].mean(axis=1)
            differences[key] = {"mean_difference": mean(values),
                                "paired_scene_bootstrap_95_interval":
                                    np.quantile(samples, [.025, .975]).tolist()}
        comparisons.append({"method": "-".join(method), "reference": "-".join(baseline),
                            "differences_method_minus_reference": differences,
                            "gained_successes": gained, "lost_successes": lost})
    return comparisons


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault(row["directory"], []).append(row["trial"])
    return {condition: {
        "attempts": len(trials),
        "successes": sum(row["success"] for row in trials),
        "success_rate": mean(row["success"] for row in trials),
        **{f"mean_{key}": mean(row[key] for row in trials) for key in METRICS[1:]},
    } for condition, trials in groups.items()}


def run(output, model_dir, download, checkpoint, scenes, draws, max_steps, conditions):
    rollout = experiment_module("generation_length")
    weights = experiment_module("recovery_training")

    uses_fine_tuning = any(policy == "fine-tuned" for policy, _ in conditions)
    model = model_files(model_dir, download)
    learned = checkpoint_digest(checkpoint) if uses_fine_tuning else None
    plan = list(schedule(scenes, draws, conditions))
    protocol = {"kind": "diffusion-evaluation", "model": model, "fine_tuned_sha256": learned,
                "max_steps": max_steps, "success": "true coverage > 0.95", "schedule": plan,
                "packages": {name: version(name) for name in
                             ("torch", "lerobot", "gym-pusht", "gymnasium", "pymunk", "numpy")},
                "sources": {Path(module.__file__).name: sha256(module.__file__) for module in
                            (rollout, rollout.adaptive, weights)},
                "cli_sha256": sha256(__file__)}
    records, starting_states = [], {}
    policy = original = fine_tuned = active = None
    with locked_run(output):
        bind_run(output, protocol)
        for item in plan:
            scene, draw = item["scene"], item["draw"]
            method = CONTROLLERS[item["controller"]]
            directory = output / item["directory"]
            sidecar = directory / (rollout.stem(scene, draw, method) + ".json")
            if not sidecar.exists():
                if policy is None:
                    if not rollout.torch.cuda.is_available():
                        raise ValueError("Diffusion Policy evaluation requires CUDA.")
                    rollout.torch.set_num_threads(4)
                    policy, _ = rollout.adaptive.load_policy(model_dir)
                    if uses_fine_tuning:
                        original = weights.tail_state(policy)
                        fine_tuned = weights.read_tail(checkpoint, learned)
                    active = "original"
                if item["policy"] != active:
                    weights.load_tail(policy, fine_tuned if item["policy"] == "fine-tuned" else original)
                    active = item["policy"]
            trial = rollout.collect(policy, scene, draw, method, directory, max_steps)
            initial = starting_states.setdefault(scene, trial["initial"])
            if not rollout.adaptive.states_match(initial, trial["initial"]):
                raise ValueError(f"Initial simulator state differs for scene {scene}.")
            records.append({**item, "trial": trial})
            print(f"{item['directory']}, scene {scene}, draw {draw}: "
                  f"{trial['final_coverage']:.2%}, {trial['model_queries']} calls", flush=True)
        summary = {"complete": True, "methods": summarize(records), "records": records}
        if conditions == CONDITIONS:
            summary["comparisons"] = compare(records, scenes, draws)
        write_json(output / "summary.json", summary)
    return {"output": output.as_posix(), "methods": summary["methods"]}
