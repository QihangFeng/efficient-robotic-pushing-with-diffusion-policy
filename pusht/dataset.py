"""Build native 16-target training windows from successful retries and expert demos."""

import hashlib
import json
from pathlib import Path

from .artifacts import archived_bytes, read_json, sha256, write_json


def recovery_sources(run, validation_scenes, *, holdout_scenes, train_only=False):
    manifest = read_json(run / "recoveries.json")
    if not manifest.get("complete"):
        raise ValueError(f"Recovery is incomplete: {run}")
    rows = [row for row in manifest["attempts"] if row["success"]]
    scenes = sorted({row["scene"] for row in rows})
    if not scenes:
        raise ValueError("The recovery run has no successful retries.")
    if not train_only and len(scenes) < 2:
        raise ValueError("Need successful retries from at least two scenes for a whole-scene split.")
    if overlap := set(scenes) & set(holdout_scenes):
        raise ValueError(f"Recovery scenes held out for evaluation: {sorted(overlap)}")
    validation = set()
    if not train_only:
        validation = set(validation_scenes if validation_scenes is not None
                         else scenes[-max(1, len(scenes) // 4):])
        if not validation or not validation < set(scenes):
            raise ValueError("Validation scenes must be a nonempty proper subset of recovered scenes.")
    return [(f"recovery-{index:03d}", "validation" if row["scene"] in validation else "train",
             row["scene"], row["total_actions"], row)
            for index, row in enumerate(rows)]


def published_sources():
    manifest = json.loads(archived_bytes("results/robotics-recovery-pilot/dataset.json"))
    return [(row["episode_id"], row["split"], row["scene"], row["n_actions"], row["source"])
            for row in manifest["episodes"] if row["group"] == "recovery"]


def trace_path(source, field, output, published):
    path = Path(source[field])
    expected = source[field + "_sha256"]
    if published:
        payload = archived_bytes(path.as_posix())
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Published trace hash differs: {path}")
        path = output / "source-traces" / f"{expected}.json.gz"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                stream.write(payload)
    elif sha256(path) != expected:
        raise ValueError(f"Recovery trace hash differs: {path}")
    return path


def run(output, recovery_run, published, validation_scenes, expert_dir, *, holdout_scenes, train_only=False):
    from .diffusion import dataset

    holdout_scenes = set(holdout_scenes)
    if not holdout_scenes:
        raise ValueError("Choose at least one evaluation scene with --holdout-scenes.")
    if not published and recovery_run is None:
        raise ValueError("Choose --published, --recovery-run, or both.")
    if train_only and validation_scenes is not None:
        raise ValueError("Choose --train-only or --validation-scenes.")
    if published and recovery_run is None and validation_scenes is not None:
        raise ValueError("The published dataset already has a fixed scene split.")
    sources = []
    if published:
        sources.extend((*row, True) for row in published_sources() if not train_only or row[1] == "train")
    if recovery_run is not None:
        new_recoveries = recovery_sources(recovery_run, validation_scenes, train_only=train_only,
                                          holdout_scenes=holdout_scenes)
        if not any(actions - max(0, source["branch_after_step"] - 1) >= dataset.HORIZON
                   for _, _, _, actions, source in new_recoveries):
            raise ValueError("The new recoveries have no complete training windows.")
        sources.extend((f"recovery-new-{index:03d}" if published else identifier,
                        split, scene, actions, source, False)
                       for index, (identifier, split, scene, actions, source) in enumerate(new_recoveries))
    train_scenes = {scene for _, split, scene, *_ in sources if split == "train"}
    validation_recoveries = {scene for _, split, scene, *_ in sources if split == "validation"}
    if overlap := train_scenes & validation_recoveries:
        raise ValueError(f"Recovery scenes appear in both dataset splits: {sorted(overlap)}")
    expert_episodes = dataset.EXPERT_TRAIN if train_only else dataset.EXPERT_EPISODES
    if overlap := (train_scenes | validation_recoveries | set(expert_episodes)) & holdout_scenes:
        raise ValueError(f"Dataset scenes held out for evaluation: {sorted(overlap)}")
    output.mkdir(parents=True, exist_ok=False)
    dataset.download_expert(expert_dir, episodes=expert_episodes)
    episodes, windows = [], []

    def add_episode(identifier, group, split, scene, source, branch, arrays):
        pixels, positions, actions = arrays
        path = output / f"{identifier}.npz"
        dataset.deterministic_npz(path, pixels, positions, actions)
        episode = {"episode_id": identifier, "group": group, "split": split, "scene": scene,
                   "file": path.resolve().as_posix(), "sha256": sha256(path),
                   "n_frames": len(pixels), "n_actions": len(actions),
                   "branch_after_step": branch, "source": source}
        episodes.append(episode)
        windows.extend(dataset.sample_windows(identifier, group, split, len(pixels), len(actions), branch))
        print(f"Prepared {identifier}: {len(actions)} actions, {split}", flush=True)

    for identifier, split, scene, actions, source, archived in sources:
        branch = source["branch_after_step"]
        suffix = trace_path(source, "trace", output, archived)
        prefix = trace_path(source, "prefix_trace", output, archived)
        arrays, _ = dataset.replay_record({
            "id": identifier, "scene": scene, "source": suffix, "prefix_source": prefix,
            "total_executed_movements": actions, "branch_after_step": branch,
        })
        add_episode(identifier, "recovery", split, scene, source, branch, arrays)
    recovery_splits = {window["split"] for window in windows}
    if recovery_splits != ({"train"} if train_only else {"train", "validation"}):
        raise ValueError("Each recovery split needs at least one complete post-branch window.")

    for episode in expert_episodes:
        arrays, _ = dataset.load_expert(episode, expert_dir)
        split = "train" if episode in dataset.EXPERT_TRAIN else "validation"
        source = {"repo_id": dataset.REPO, "revision": dataset.REVISION, "episode": episode}
        add_episode(f"expert-{episode:06d}", "expert", split, episode, source, 0, arrays)
    counts = {f"{group}_{split}": sum(row["group"] == group and row["split"] == split for row in windows)
              for group in ("expert", "recovery") for split in ("train", "validation")}
    manifest = {"complete": True, "schema_version": 1, "published_recovery_inputs": published,
                "counts": counts, "episodes": episodes, "windows": windows}
    if train_only:
        manifest["train_only"] = True
    manifest["holdout_scenes"] = sorted(holdout_scenes)
    write_json(output / "dataset.json", manifest)
    return {"manifest": (output / "dataset.json").as_posix(), "windows": counts}
