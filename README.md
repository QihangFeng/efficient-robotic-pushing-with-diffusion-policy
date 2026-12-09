# Adaptive Execution and Self-Imitation-Based Fine-Tuning for Robotic Pushing

In **PushT**, a simulated pusher moves a T-shaped block into a goal outline. We combine an adaptive controller with fine-tuning on successful retries to complete more pushes with fewer calls to Diffusion Policy.

[Live demo](https://qihangfeng.github.io/efficient-robotic-pushing-with-diffusion-policy/) **|** [Final report](course-deliverables/final-report/final-report.pdf) **|** [Dataset](https://huggingface.co/datasets/QihangFeng/pusht-expert-and-recovery) **|** [Checkpoints](https://huggingface.co/QihangFeng/pusht-checkpoints)

[Getting started](#getting-started) **|** [Results](#results) **|** [How it works](#how-it-works) **|** [Credits](#credits)

## Getting started

To run PushT locally, you’ll need Git, Python 3.11, and an NVIDIA GPU with CUDA support. The setup was tested on a GTX 1650 with 4 GB of VRAM and 16 GB of system RAM.

### 1. Create the virtual environment and install dependencies

```powershell
git clone https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy.git
cd efficient-robotic-pushing-with-diffusion-policy
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-pusht.txt
```

If the Windows launcher cannot find Python 3.11, run `-m venv .venv` with the full path to your Python 3.11 executable.

### 2. Install the replay viewer dependencies

Install Node.js 22.12 or later, then run this from the repository root.

```powershell
npm --prefix frontend ci
```

`--prefix frontend` runs the install in the `frontend/` folder. `npm ci` installs React, Vite, and the other JavaScript packages at the versions listed in `frontend/package-lock.json`.

### 3. Download the dataset and checkpoints

Run both commands from the repository root. `--local-dir` creates the destination folders as needed.

```powershell
.\.venv\Scripts\hf.exe download QihangFeng/pusht-expert-and-recovery `
    --repo-type dataset `
    --local-dir .\data

.\.venv\Scripts\hf.exe download QihangFeng/pusht-checkpoints `
    --repo-type model `
    --local-dir .\data\checkpoints
```

```text
data/
├── expert/
├── expert-and-recovery/
└── checkpoints/
```

### 4. Run and inspect one attempt

Choose the model weights with `--policy` and the execution rule with `--controller`.

| Workflow | `--policy` | `--controller` |
|---|---|---|
| Original baseline | `original` | `fixed-eight` |
| Adaptive controller alone | `original` | `adaptive` |
| Fine-tuned model alone | `fine-tuned` | `fixed-eight` |
| Combined method | `fine-tuned` | `adaptive` |

This example runs the combined method.

```powershell
.\.venv\Scripts\python.exe -m pusht evaluate `
    --policy fine-tuned `
    --controller adaptive `
    --scenes 5 `
    --draw-offsets 100 `
    --max-steps 300 `
    --output-dir results/example
```

- `--scenes 5` selects starting scene 5. In PowerShell, use `--scenes (m..n)` for a range. For example, `--scenes (5..10)` runs scenes 5 through 10 inclusive.
- `--draw-offsets 100` adds 100 to the scene seed, giving prediction seed 105. Change the offset for another draw on the same scene.
- `--max-steps 300` allows up to 300 movements.
- `--output-dir` sets where the summary and trace are saved. Use a new or empty folder if you change settings.

Read the first attempt’s outcome and metrics from the summary.

```powershell
(Get-Content .\results\example\summary.json -Raw |
    ConvertFrom-Json).records[0].trial |
    Select-Object success, final_coverage, steps, model_queries, wall_seconds
```

To replay the attempt, open the viewer and choose **Import from local**. Select `results/example/`.

```powershell
.\.venv\Scripts\python.exe -m pusht --replay
```

See the [CLI guide](reports/cli.md) for more options.

## Results

We fine-tuned on LeRobot expert episodes 0–63 and 20 recovery trajectories from scenes 2, 3, 4, 6, and 7, validated on expert episodes 64–79 and 11 recovery trajectories from scenes 15, 16, and 18, and tested all four configurations on **40 held-out scenes** (170–209) with two prediction draws per scene, for **80 runs per configuration**. A push succeeds if the block covers more than 95% of the goal within 300 movements. The averages include failed runs, and runtime was measured across multiple sessions.

| Setup | Successful pushes | Average final coverage | Average model calls | Average runtime |
|---|---:|---:|---:|---:|
| Original model, fixed eight | 46/80 (57.5%) | 90.96% | 29.03 | 143.26 s |
| Original model, adaptive 8/12 | 48/80 (60.0%) | 91.59% | 25.34 | 135.95 s |
| Fine-tuned model, fixed eight | 56/80 (70.0%) | **92.01%** | 27.66 | 136.07 s |
| Fine-tuned model, adaptive 8/12 | **60/80 (75.0%)** | 91.88% | **22.51** | **120.92 s** |

The combined method raised success from **57.5% to 75.0%** and used **22.4% fewer model calls** than the original fixed-eight baseline. It gained 23 successes and lost 9 on matched runs. Adding adaptive execution to the fine-tuned model cut calls by 18.6%.

[Browse the saved attempts and ablation summary](results/README.md).

## How it works

Diffusion Policy uses camera images and pusher positions to plan a sequence of movements. The original baseline executes the first eight movements, then asks the model for a new plan.

### Adaptive execution

After movement 8, the controller can reuse up to four more movements from the same plan if the camera and path checks pass. A separate camera check can trigger early replanning after a confirmed drop in goal coverage.

![Fixed-eight and adaptive execution workflows](course-deliverables/assets/pusht-execution-workflows.png)

### Recovery fine-tuning

We restart from saved states in failed pushes and keep retries that reach the goal. We mix them with expert demonstrations and use that data to fine-tune only the model’s final convolution block.

![Recovery fine-tuning with expert demonstrations and successful retries](course-deliverables/assets/recovery-fine-tuning-workflow.png)

## Credits

- [Diffusion Policy](https://arxiv.org/abs/2303.04137), the original method by Chi et al.
- [Gym-PushT](https://github.com/huggingface/gym-pusht), the simulator.
- [LeRobot](https://github.com/huggingface/lerobot/tree/v0.3.3), which provides the [pretrained model](https://huggingface.co/lerobot/diffusion_pusht) and [expert demonstrations](https://huggingface.co/datasets/lerobot/pusht).
- [SIME](https://arxiv.org/abs/2505.01396), related work on learning from a policy’s own experience.
