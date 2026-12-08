# Matched PushT comparison of visual SAC and fixed-eight Diffusion Policy

**On the same 40 starting scenes, the saved visual SAC policy completed 0 of 40 pushes. The original fixed-eight Diffusion Policy completed 46 of 80 attempts (57.5%).** SAC runs once per scene, while Diffusion Policy runs twice with different prediction randomness. Mean final coverage was 6.37% for SAC and 90.96% for fixed eight.

## Setup

We ran the final checkpoint from the [100,000-movement SAC training run](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/blob/ec30762cc476bac7f9d5c97dc0a71e573c8ce37b/reports/history/visual-sac-training.md) once per scene in deterministic inference mode. That checkpoint was trained online using standard Stable-Baselines3 SAC, one training seed, and Gym-PushT rewards. The comparison reuses both saved original fixed-eight prediction draws for scenes 170–209 from the [Diffusion Policy confirmation](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/blob/ec30762cc476bac7f9d5c97dc0a71e573c8ce37b/reports/recovery-confirmation.md). Those scenes were outside the SAC training and development seed ranges. We used the original pretrained Diffusion Policy as the comparator and kept both policies frozen.

Both policies use two camera frames and their pusher positions, absolute x–y movement commands, and a 300-movement limit. Success requires true target coverage strictly above 95%. We matched the initial physical state and rendered image for both Diffusion Policy draws in every scene. Initial coverage matches within `1e-12`, the existing tolerance for the final digits of the geometry calculation. Peak coverage includes the starting scene. For paired differences, we average the two Diffusion Policy draws within each scene and then resample the 40 scenes.

## Results on the 40 shared starting scenes

| Policy | Completed pushes | Mean final coverage | Mean peak coverage | Mean movements |
|---|---:|---:|---:|---:|
| Visual SAC, 100,000 training movements | 0/40 (0%) | 6.37% | 7.18% | 300.00 |
| Original Diffusion Policy, fixed eight | 46/80 (57.5%) | 90.96% | 93.97% | 228.44 |

All SAC attempts reached the movement limit. SAC briefly improved on starting coverage in six scenes and finished above starting coverage in four. Its best peak was 37.65% on scene 171. The paired success difference (SAC minus fixed eight) was −57.5 percentage points, with a 40-scene bootstrap interval of −70.0 to −45.0 percentage points. This interval describes variation across starting scenes for the two saved policies. The result concerns one SAC training seed and the stated training budget.

## Rerun with the current CLI

Install the isolated dependencies from the [CLI guide](cli.md#run-visual-sac) and use a Git clone with history. The published SAC checkpoint is stored outside Git. Place it at `data/checkpoints/visual-sac/movements-100000.zip` and run from the repository root.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pusht sac evaluate
```

The command evaluates SAC once on each of the 40 scenes and compares it with the two saved fixed-eight draws per scene. The default destination is `results/cli-sac-evaluation-repeat/`. Use `--output-dir` to choose a fresh directory for another run. See the [archived comparison instructions](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/blob/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5/reports/2026-11-06-robotics-visual-sac-comparison.md#reproduction) for the original commands.

All six focused tests passed. A separate artifact check verified source and checkpoint hashes, all 40 starting-state matches, the 80 saved fixed-eight records, the movement and success rules, and the reported metrics and intervals. The [protocol](../results/visual-sac/protocol.json), [step traces](../results/visual-sac/sac-traces.json.gz), and [per-scene summary](../results/visual-sac/summary.json) record the comparison.
