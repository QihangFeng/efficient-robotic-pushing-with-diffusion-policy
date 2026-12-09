"""Resample the continuation of a recorded failed fixed-eight push."""

import hashlib
import json

from .artifacts import PUBLISHED_TAIL, archived_bytes, read_json, sha256, write_json
from .evaluation import checkpoint_digest, model_files


def published_fixed_eight(source):
    archive = "results/robotics-recovery-fixed8"
    source_protocol = archived_bytes(f"{archive}/protocol.json")
    protocol = json.loads(source_protocol)
    expected = {"arm": "recovery8", "inner_method": "fixed8",
                "head_digest": protocol["final_head"]["tensor_digest"],
                "protocol_sha256": hashlib.sha256(source_protocol).hexdigest()}
    if read_json(source / "model-binding.json") != expected:
        raise ValueError(f"Expected the published fine-tuned fixed-eight results: {source}")
    evaluation = archived_bytes(f"{archive}/evaluation.json")
    summary = json.loads(evaluation)
    fingerprints = protocol["fingerprints"]
    model = {"config_sha256": fingerprints["data/raw/robotics/diffusion_pusht/config.json"],
             "weights_sha256": fingerprints["data/raw/robotics/diffusion_pusht/model.safetensors"]}
    records = [{"trial": row["trial"], "policy": "fine-tuned", "controller": "fixed-eight"}
               for row in summary["records"]]
    run_protocol = {"kind": "diffusion-evaluation", "max_steps": protocol["max_steps"], "model": model,
                    "fine_tuned_sha256": protocol["final_head"]["sha256"]}
    return run_protocol, {**summary, "records": records}, hashlib.sha256(evaluation).hexdigest()


def planned_branches(path):
    if path is None:
        return None
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("A branch plan must be a nonempty JSON list.")
    plan = {}
    for row in rows:
        if not isinstance(row, dict) or any(type(row.get(field)) is not int for field in ("scene", "draw", "branch_step")):
            raise ValueError("Each branch plan entry needs integer scene, draw, and branch_step fields.")
        pair = (row["scene"], row["draw"])
        if pair in plan or not 0 <= min(pair) <= max(pair) < 2**32 or not 1 <= row["branch_step"] <= 284:
            raise ValueError(f"Invalid or repeated branch plan entry for scene {pair[0]}, draw {pair[1]}.")
        plan[pair] = row["branch_step"]
    return plan


def failed_prefixes(source, branch_step, *, policy="original", branch_plan=None):
    from .diffusion import rollout

    plan = planned_branches(branch_plan)
    archived = not (source / "protocol.json").exists() and policy == "fine-tuned"
    if archived:
        protocol, summary, summary_hash = published_fixed_eight(source)
    else:
        protocol = read_json(source / "protocol.json")
        path = source / "summary.json"
        summary = read_json(path)
        summary_hash = sha256(path)
    if protocol.get("kind") != "diffusion-evaluation" or protocol["max_steps"] != 300:
        raise ValueError("Recovery needs a completed 300-movement Diffusion Policy evaluation.")
    if not summary.get("complete"):
        raise ValueError(f"Evaluation is incomplete: {source}")
    directory = source if archived else source / f"{policy}-fixed-eight"
    prefixes = []
    for item in summary["records"]:
        trial = item["trial"]
        if (item["policy"], item["controller"]) != (policy, "fixed-eight") or trial["success"]:
            continue
        scene, draw = trial["scene"], trial["draw"]
        if plan is not None and (scene, draw) not in plan:
            continue
        if trial["method"] != "fixed8":
            raise ValueError(f"Expected a fixed-eight recording for scene {scene}, draw {draw}.")
        branch = plan[(scene, draw)] if plan is not None else branch_step
        if archived:
            sidecar = directory / (rollout.stem(scene, draw, "fixed8") + ".json")
            if read_json(sidecar) != trial:
                raise ValueError(f"Attempt differs from the published record: {sidecar}")
        trace = rollout.verify_trial(trial, directory, [scene], [draw], 300)
        if branch is None or not 1 <= branch <= len(trace["steps"]) - 16:
            raise ValueError(f"Branch movement leaves fewer than 16 movements for scene {scene}, draw {draw}.")
        prefixes.append((trial, trace, (directory / trial["trace"]).resolve(), branch))
    if plan is not None:
        missing = plan.keys() - {(trial["scene"], trial["draw"]) for trial, _, _, _ in prefixes}
        if missing:
            scene, draw = min(missing)
            raise ValueError(f"No failed {policy} fixed-eight attempt for scene {scene}, draw {draw}.")
    if not prefixes:
        raise ValueError(f"The evaluation contains no failed {policy} fixed-eight attempts.")
    return protocol, summary_hash, prefixes


def run(source, output, model_dir, branch_step, retries, first_seed, *, policy="original",
        checkpoint=PUBLISHED_TAIL, branch_plan=None):
    from .diffusion import recovery as replay
    from .diffusion import rollout
    from .diffusion import training as weights

    protocol, summary_hash, prefixes = failed_prefixes(source, branch_step, policy=policy, branch_plan=branch_plan)
    model = model_files(model_dir, download=False)
    if model != protocol["model"]:
        raise ValueError("Use the same original checkpoint and configuration as the input evaluation.")
    learned = checkpoint_digest(checkpoint) if policy == "fine-tuned" else None
    if policy == "fine-tuned" and learned != protocol.get("fine_tuned_sha256"):
        raise ValueError("Use the same fine-tuned checkpoint as the input evaluation.")
    if not rollout.torch.cuda.is_available():
        raise ValueError("Recovery requires CUDA.")
    rollout.torch.set_num_threads(4)
    loaded_policy, _ = rollout.adaptive.load_policy(model_dir)
    if learned is not None:
        weights.load_tail(loaded_policy, weights.read_tail(checkpoint, learned))
    rollout.configure(loaded_policy, "fixed8")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "kind": "failed-push-recovery", "source": source.resolve().as_posix(),
        "source_summary_sha256": summary_hash, "model": model, "policy": policy, "fine_tuned_sha256": learned,
        "branch_step": branch_step, "retry_seeds": list(range(first_seed, first_seed + retries)),
        "schedule": [{"scene": trial["scene"], "draw": trial["draw"], "branch_step": branch}
                     for trial, _, _, branch in prefixes],
    })
    attempts = []
    for trial, trace, prefix, branch in prefixes:
        scene, draw = trial["scene"], trial["draw"]
        directory = output / f"scene-{scene}-draw-{draw}"
        directory.mkdir()
        rows = [{**trace["steps"][0], "before": trace["initial"]}, *trace["steps"][1:]]
        record = {"episode": {"seed": scene}, "rows": rows}
        case = {"event": {"branch_step": branch}}
        for seed in range(first_seed, first_seed + retries):
            result = replay.continuation(loaded_policy, record, case, seed, "replan_once", directory)
            suffix = (directory / result["trace"]).resolve()
            attempts.append({
                "scene": scene, "draw": draw, "retry_seed": seed, "success": result["success"],
                "branch_after_step": branch, "total_actions": result["total_actions"],
                "trace": suffix.as_posix(), "trace_sha256": sha256(suffix),
                "prefix_trace": prefix.as_posix(), "prefix_trace_sha256": trial["trace_sha256"],
            })
    write_json(output / "recoveries.json", {"complete": True, "attempts": attempts})
    return {"output": output.as_posix(), "attempts": len(attempts),
            "successful_retries": sum(row["success"] for row in attempts)}
