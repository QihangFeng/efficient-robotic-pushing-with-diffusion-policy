"""Resample the continuation of a recorded failed fixed-eight push."""

from .artifacts import read_json, sha256, write_json
from .evaluation import model_files
from .legacy import experiment_module


def failed_prefixes(source, branch_step):
    rollout = experiment_module("generation_length")

    protocol = read_json(source / "protocol.json")
    summary = read_json(source / "summary.json")
    if protocol.get("kind") != "diffusion-evaluation" or protocol["max_steps"] != 300:
        raise ValueError("Recovery needs a completed 300-movement Diffusion Policy evaluation.")
    if not summary.get("complete"):
        raise ValueError(f"Evaluation is incomplete: {source}")
    prefixes = []
    for item in summary["records"]:
        trial = item["trial"]
        if (item["policy"], item["controller"]) != ("original", "fixed-eight") or trial["success"]:
            continue
        directory = source / "original-fixed-eight"
        scene, draw = trial["scene"], trial["draw"]
        trace = rollout.verify_trial(trial, directory, [scene], [draw], 300)
        if not 1 <= branch_step <= len(trace["steps"]) - 16:
            raise ValueError(f"Branch movement leaves fewer than 16 movements for scene {scene}.")
        prefixes.append((trial, trace, (directory / trial["trace"]).resolve()))
    if not prefixes:
        raise ValueError("The evaluation contains no failed original fixed-eight attempts.")
    return protocol, prefixes


def run(source, output, model_dir, branch_step, retries, first_seed):
    replay = experiment_module("failure_investigation")
    rollout = experiment_module("generation_length")

    protocol, prefixes = failed_prefixes(source, branch_step)
    model = model_files(model_dir, download=False)
    if model != protocol["model"]:
        raise ValueError("Use the same original checkpoint and configuration as the input evaluation.")
    if not rollout.torch.cuda.is_available():
        raise ValueError("Recovery requires CUDA.")
    rollout.torch.set_num_threads(4)
    policy, _ = rollout.adaptive.load_policy(model_dir)
    rollout.configure(policy, "fixed8")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "kind": "failed-push-recovery", "source": source.resolve().as_posix(),
        "source_summary_sha256": sha256(source / "summary.json"), "model": model,
        "branch_step": branch_step, "retry_seeds": list(range(first_seed, first_seed + retries)),
    })
    attempts = []
    for trial, trace, prefix in prefixes:
        scene, draw = trial["scene"], trial["draw"]
        directory = output / f"scene-{scene}-draw-{draw}"
        directory.mkdir()
        rows = [{**trace["steps"][0], "before": trace["initial"]}, *trace["steps"][1:]]
        record = {"episode": {"seed": scene}, "rows": rows}
        case = {"event": {"branch_step": branch_step}}
        for seed in range(first_seed, first_seed + retries):
            result = replay.continuation(policy, record, case, seed, "replan_once", directory)
            suffix = (directory / result["trace"]).resolve()
            attempts.append({
                "scene": scene, "draw": draw, "retry_seed": seed, "success": result["success"],
                "branch_after_step": branch_step, "total_actions": result["total_actions"],
                "trace": suffix.as_posix(), "trace_sha256": sha256(suffix),
                "prefix_trace": prefix.as_posix(), "prefix_trace_sha256": trial["trace_sha256"],
            })
    write_json(output / "recoveries.json", {"complete": True, "attempts": attempts})
    return {"output": output.as_posix(), "attempts": len(attempts),
            "successful_retries": sum(row["success"] for row in attempts)}
