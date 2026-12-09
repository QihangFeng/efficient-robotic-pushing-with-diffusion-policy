"""Fine-tune the final Diffusion Policy convolution block."""

from .artifacts import bind_run, locked_run, read_json, sha256, write_json
from .evaluation import model_files


def run(manifest, output, model_dir, steps):
    from .diffusion import baseline, training

    model = model_files(model_dir, download=False)
    manifest_info = read_json(manifest)
    if not manifest_info.get("complete"):
        raise ValueError(f"Prepared dataset is incomplete: {manifest}")
    dataset = training.PreparedWindows(manifest)
    checkpoints = [*range(200, steps, 200), steps]
    validation = [] if manifest_info.get("train_only") else [0, *checkpoints]
    settings = {**training.SETTINGS, "optimizer_steps": steps, "validation_steps": validation,
                "checkpoint_steps": checkpoints, "selection": f"final_{steps}_only"}
    protocol = {"kind": "diffusion-fine-tuning", "model": model, "settings": settings,
                "manifest_sha256": sha256(manifest), "trainer_sha256": sha256(training.__file__)}
    with locked_run(output):
        bind_run(output, protocol)
        report_path = output / "training.json"
        bindings = {**dataset.bindings, (output / "protocol.json").as_posix(): sha256(output / "protocol.json"),
                    (model_dir / "config.json").as_posix(): model["config_sha256"],
                    (model_dir / "model.safetensors").as_posix(): model["weights_sha256"]}
        if report_path.exists():
            report = read_json(report_path)
            head = report["final_head"]
            if (not report["complete"] or report["settings"] != settings or report["bindings"] != bindings
                    or sha256(head["path"]) != head["sha256"]):
                raise ValueError(f"Completed training report or checkpoint differs: {report_path}")
        else:
            training.gpu_guard()
            training.torch.set_num_threads(4)
            policy, _ = baseline.load_policy(model_dir)
            report = training.train(policy, dataset, output / "checkpoint", settings, bindings)
            write_json(report_path, report)
    return {"checkpoint": report["final_head"]["path"], "optimizer_steps": report["final_head"]["optimizer_step"]}
