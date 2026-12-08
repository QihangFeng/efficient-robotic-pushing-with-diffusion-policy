# PushT results

The four Diffusion Policy configurations use the same 40 starting scenes with two prediction draws per scene. Visual SAC runs once per scene.

| Results | Configuration | Attempts |
|---|---|---:|
| [Baseline](baseline/) | Original weights, fixed eight | 80 |
| [Adaptive only](adaptive-only/) | Original weights, adaptive 8/12 | 80 |
| [Fine-tuned only](fine-tuned-only/) | Fine-tuned weights, fixed eight | 80 |
| [Combined](combined/) | Fine-tuned weights, adaptive 8/12 | 80 |
| [Visual SAC](visual-sac/) | Visual SAC, deterministic inference | 40 |

Each Diffusion Policy attempt has a JSON record and a compressed step trace named by scene and draw. The demo pairs the baseline and combined traces. See the [summary of all 320 Diffusion Policy attempts](ablation-summary.json) and the [four-configuration report](../reports/four-configuration-ablation.md).

Visual SAC keeps its [comparison summary](visual-sac/summary.json) and [step traces](visual-sac/sac-traces.json.gz) together. The CLI uses the [fine-tuning record](fine-tuned-only/training.json) and the [SAC checkpoint record](visual-sac/training/movements-100000.json) to verify the published checkpoints.

## Historical results

Collection manifests, startup checks, audits, and earlier training and feasibility records are available in the [previous results layout](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/eb67356b59571a51c9b29aceacabf784d3a9b2cb/results). The [archived results index](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/blob/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5/results/README.md) covers earlier experiments and raw recovery trajectories. Use the [frozen `fc2b5c7` checkout](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5) to verify the published runs with their original paths and hashes.
