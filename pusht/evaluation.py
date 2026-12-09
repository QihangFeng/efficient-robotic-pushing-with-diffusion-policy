"""Shared Diffusion Policy rollout and matched ablation commands."""

from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory

from .artifacts import (
    PUBLISHED_TAIL, bind_run, locked_run, read_json, sha256, write_json,
)


CONTROLLERS = {"fixed-eight": "fixed8", "adaptive": "adaptive12"}
CONDITIONS = (
    ("original", "fixed-eight"), ("original", "adaptive"),
    ("fine-tuned", "fixed-eight"), ("fine-tuned", "adaptive"),
)
ABLATION_SCENES = tuple(range(170, 210))
ABLATION_DRAWS = (60000, 70000)
METRICS = ("success", "final_coverage", "model_queries", "wall_seconds")
PAIRED_CONDITIONS = ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2))
# These CLI revisions use the same evaluation procedure with different reuse or progress messages.
LEGACY_EVALUATOR_HASHES = {
    "cb5a6c91b10f4e105b103f345b944a55a640c0dbe6217f3d95b7b9de1c8e3bfb",
    "05268d950c05e2d31728eabf4115614707c8d2efa30f31708e36d473890d8593",
    "0ebfc5215e9c99e670a658f913163d1fb768697e2a2312d9a04fd918dcd51921",
    "f96b542c1b97fa50df578e9ae9e0c991cda0e4b250694b64616e989e53efe9cb",
}
# Only these two rollout revisions differ in progress text and its label argument.
LOGGING_ROLLOUT_HASHES = (
    "ae1b49771b5a05c0d155540ffeee114de03f13381a86ced2c203421b12747511",
    "2a9670c3bb828e73486fdc177d1b17374aac33d3ac2eaa1e4044dea80c6d3c6f",
)
# These revisions load and apply the same weights during evaluation.
WEIGHT_LOADER_HASHES = (
    "92bac517ca8e000ebb05e6922087ff8e2eac9326af86296b249936c1998413c3",
    "ce2ee30e68d386ec64bf2a78a6e0dd407a6f1e7a2480877fa3dbedd5c4b982db",
)


def schedule(scenes, draws, conditions):
    """Rotate condition order across scene/draw pairs."""
    for index, (scene, draw) in enumerate((s, d) for s in scenes for d in draws):
        offset = index % len(conditions)
        for policy, controller in conditions[offset:] + conditions[:offset]:
            yield {"scene": scene, "draw": draw, "policy": policy, "controller": controller,
                   "directory": f"{policy}-{controller}"}


def model_files(model_dir, download):
    from .diffusion import setup as feasibility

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
        expected = read_json(Path("results/fine-tuned-only/training.json"))["final_head"]["sha256"]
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


def same_rollout_sources(saved, current):
    if not isinstance(saved, dict):
        return False
    comparable = saved.copy()
    for name, revisions in (("rollout.py", LOGGING_ROLLOUT_HASHES), ("training.py", WEIGHT_LOADER_HASHES)):
        if saved.get(name) in revisions and current.get(name) in revisions:
            comparable[name] = current[name]
    return comparable == current


def reusable_attempts(source, protocol):
    saved = read_json(source / "protocol.json")
    if saved.get("kind") != protocol["kind"] or not isinstance(saved.get("schedule"), list):
        raise ValueError(f"Choose a Diffusion Policy evaluation folder for --reuse-from: {source}")
    shared_fields = ("model", "max_steps", "success", "packages")
    if (any(saved.get(field) != protocol[field] for field in shared_fields)
            or not same_rollout_sources(saved.get("sources"), protocol["sources"])):
        return []
    same_tail = saved.get("fine_tuned_sha256") == protocol["fine_tuned_sha256"]
    return [item for item in protocol["schedule"] if item in saved["schedule"]
            and (item["policy"] == "original" or same_tail)]


def reuse_attempt(rollout, source_dir, sidecar, item, max_steps):
    source_record = source_dir / sidecar.name
    if not source_record.is_file():
        return None
    method = CONTROLLERS[item["controller"]]
    scene, draw = item["scene"], item["draw"]
    try:
        trial = read_json(source_record)
        if (trial["scene"], trial["draw"], trial["method"]) != (scene, draw, method):
            raise ValueError("Attempt identity differs.")
        rollout.verify_trial(trial, source_dir, [scene], [draw], max_steps)
    except (AssertionError, KeyError, ValueError) as error:
        raise ValueError(f"Could not verify the saved attempt: {source_record}") from error

    trace = sidecar.with_suffix(".trace.json.gz")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reuse-", dir=sidecar.parent) as temp:
        staged_trace = Path(temp) / "trace"
        staged_record = Path(temp) / "record"
        copyfile(source_record.with_suffix(".trace.json.gz"), staged_trace)
        if sha256(staged_trace) != trial["trace_sha256"]:
            raise ValueError(f"The trace changed while copying the saved attempt: {source_record}")
        write_json(staged_record, trial)
        if trace.exists():
            # A retry can finish an import interrupted after publishing its verified trace.
            if sha256(trace) != trial["trace_sha256"]:
                raise ValueError(f"The existing trace differs from the saved attempt: {trace}")
        else:
            staged_trace.replace(trace)
        staged_record.replace(sidecar)
    return trial


def run(output, model_dir, download, checkpoint, scenes, draws, max_steps, conditions, *, reuse_from=None):
    if reuse_from is not None and reuse_from.resolve() == output.resolve():
        raise ValueError("Use different folders for --reuse-from and --output-dir.")
    from .diffusion import rollout
    from .diffusion import training as weights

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
        available = reusable_attempts(reuse_from, protocol) if reuse_from is not None else ()
        saved_protocol = output / "protocol.json"
        if saved_protocol.is_file():
            saved = read_json(saved_protocol)
            saved_hash = saved.get("cli_sha256")
            if saved_hash in LEGACY_EVALUATOR_HASHES:
                protocol["cli_sha256"] = saved_hash
                if same_rollout_sources(saved.get("sources"), protocol["sources"]):
                    protocol["sources"] = saved["sources"]
        bind_run(output, protocol)
        for item in plan:
            scene, draw = item["scene"], item["draw"]
            method = CONTROLLERS[item["controller"]]
            label = "baseline" if item["policy"] == "original" else item["policy"]
            configuration = f"{label}-{item['controller']}"
            directory = output / item["directory"]
            sidecar = directory / (rollout.stem(scene, draw, method) + ".json")
            trial = None
            if item in available and not sidecar.exists():
                trial = reuse_attempt(rollout, reuse_from / item["directory"], sidecar, item, max_steps)
                if trial is not None:
                    print(f"Reused {configuration}, scene {scene}, draw {draw} from {reuse_from}", flush=True)
            if trial is None and not sidecar.exists():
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
            if trial is None:
                trial = rollout.collect(policy, scene, draw, method, directory, max_steps, policy_label=label)
            initial = starting_states.setdefault(scene, trial["initial"])
            if not rollout.adaptive.states_match(initial, trial["initial"]):
                raise ValueError(f"Initial simulator state differs for scene {scene}.")
            records.append({**item, "trial": trial})
            message = (f"{configuration}, scene {scene}, draw {draw}: "
                       f"{trial['final_coverage']:.2%}, {trial['model_queries']} calls")
            divider = "=" * len(message)
            print(divider, message, divider, sep="\n", flush=True)
        summary = {"complete": True, "methods": summarize(records), "records": records}
        if conditions == CONDITIONS:
            summary["comparisons"] = compare(records, scenes, draws)
        write_json(output / "summary.json", summary)
    return {"output": output.as_posix(), "methods": summary["methods"]}
