# PushT data

Git tracks this guide. The datasets, model weights, and local archives are stored on disk and ignored by Git.

| Folder | Contents |
|---|---|
| `expert/` | The 80 pinned LeRobot expert demonstrations under `hf-v2-a16737f/`, including camera videos, trajectory tables, and source metadata. `prepare-data` fetches missing episodes here. |
| `expert-and-recovery/` | Prepared expert and successful retry examples with RGB frames, pusher positions, and action targets. `published/` contains the original arrays and metadata with the current file paths. `prepare-data` writes a fresh dataset and its `dataset.json` manifest under `cli-dataset/` by default. |
| `checkpoints/` | Original Diffusion Policy weights and config in `diffusion-policy/original/`, the published fine-tuned weights and training state in `diffusion-policy/fine-tuned/`, and the endpoint-padding candidate in `diffusion-policy/endpoint-padding/`. `visual-sac/movements-100000.zip` contains the evaluated SAC checkpoint. |
| `archive/` | Retention and preservation checkpoints, diagnostic baseline controls, original recovery-pilot metadata, the expert ZIP, and historical visual SAC checkpoints. |

The published manifests and frozen experiment branches still record their original paths. For exact verification, use a separate checkout of the corresponding commit with its original data layout.

See the [CLI guide](../reports/cli.md) for commands that prepare data and load checkpoints.
