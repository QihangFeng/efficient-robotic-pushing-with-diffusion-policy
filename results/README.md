# PushT results

The final report, presentation, and replay demo use the evidence below.

| Results | Evidence |
|---|---|
| [Recovery confirmation](recovery-confirmation/) | 240 held-out attempts across three configurations and the recordings used by the demo. |
| [Four-configuration ablation](recovery-fixed8/) | 80 additional fine-tuned fixed-eight attempts and the [summary of all 320 runs](recovery-fixed8/summary.json). |
| [Visual SAC comparison](visual-sac-comparison/) | The 40 held-out SAC runs and the comparison against the original fixed-eight policy. |
| [Visual SAC training](visual-sac-training/standard-01/) | Training records for the 100,000-movement checkpoint used in that comparison. |

## Training and setup evidence

- [Recovery pilot](recovery-pilot/) contains the dataset manifest, training log, protocol, model bindings, smoke check, summary, and audit for the fine-tuned checkpoint.
- [Recovery data audit](recovery-feasibility/data-audit.json) records the source trajectories and training windows.
- [Laptop feasibility summary](feasibility/summary.json) records the tested environment and pinned public checkpoint.

## Historical results

The [archived results index](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/blob/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5/results/README.md) describes the earlier experiments, raw recovery trajectories, and development runs. See the [archived reports](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/ec30762cc476bac7f9d5c97dc0a71e573c8ce37b/reports) for the corresponding write-ups. Use the [frozen `fc2b5c7` checkout](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5) for exact verification with the original paths and hashes.
