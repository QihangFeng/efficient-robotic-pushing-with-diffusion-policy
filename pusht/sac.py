"""Train and evaluate the visual SAC comparator."""

import hashlib
import json

from .artifacts import archived_bytes
from .legacy import experiment_module


def train(output):
    visual_sac_training = experiment_module("visual_sac_training")

    summary = archived_bytes("results/robotics-visual-sac-pilot/pilot/summary.json")
    source = archived_bytes("experiments/robotics_visual_sac.py")
    reference = json.loads(summary)
    source_sha256 = hashlib.sha256(source).hexdigest()
    if reference["source_sha256"] != source_sha256 or not reference["resource_guard_passed"]:
        raise ValueError("The published SAC pilot feasibility record does not match its source.")
    training = visual_sac_training.train(
        output, output / "checkpoints", source_sha256, hashlib.sha256(summary).hexdigest(),
    )
    return {"output": output.as_posix(), "movements": training["movements"],
            "stop_reason": training["stop_reason"]}


def evaluate(output, checkpoint_record, scenes):
    visual_sac_comparison = experiment_module("visual_sac_comparison")

    visual_sac_comparison.run(output, checkpoint_record, scenes)
    return {"output": output.as_posix()}
