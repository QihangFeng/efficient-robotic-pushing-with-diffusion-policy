# Adaptive Execution and Self-Imitation-Based Fine-Tuning for Robotic Pushing

In **PushT**, a simulated pusher moves a T-shaped block into a goal outline. We combine an adaptive controller with fine-tuning on successful retries to complete more pushes with fewer calls to Diffusion Policy.

[Live demo](https://qihangfeng.github.io/efficient-robotic-pushing-with-diffusion-policy/) **|** [Final report](course-deliverables/final-report/final-report.pdf) **|** [Dataset](https://huggingface.co/datasets/QihangFeng/pusht-expert-and-recovery) **|** [Checkpoints](https://huggingface.co/QihangFeng/pusht-checkpoints)

[Getting started](#getting-started) **|** [Results](#results) **|** [How it works](#how-it-works) **|** [Credits](#credits) **|** [License](#license)

## Getting started

To run PushT locally, you’ll need Git, [Python 3.11](https://www.python.org/downloads/release/python-3119/), and an NVIDIA GPU with CUDA support. The setup was tested on a GTX 1650 with 4 GB of VRAM and 16 GB of system RAM.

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
You can skip this step if you don't plan to use the replay viewer.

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

After downloading, your `data/` folder should look like this.

```text
data/
├── expert/
├── expert-and-recovery/
└── checkpoints/
```

### 4. Run and replay one attempt

This example runs the fine-tuned policy with the adaptive controller.

```powershell
.\.venv\Scripts\python.exe -m pusht evaluate `
    --policy fine-tuned `
    --controller adaptive `
    --scenes 500 `
    --draw-offsets 10000 `
    --max-steps 300 `
    --output-dir results/example
```

- `--scenes 500` selects the starting scene. Use `--scenes (500..505)` in PowerShell to run scenes 500 through 505 inclusive.
- `--draw-offsets 10000` adds 10000 to the scene seed, giving prediction seed 10500.
- `--max-steps 300` limits each attempt to 300 movements.
- `--output-dir` chooses where the traces and `summary.json` are saved.

When the run finishes, open the replay viewer.

```powershell
.\.venv\Scripts\python.exe -m pusht --replay
```

Click **Import from local** and select the entire `results/example/` folder. Press **Play** or drag the movement slider to inspect the attempt.

See the [CLI guide](reports/cli.md) for more options.

### 5. Reproduce the ablation results

Use the checkpoints from step 3 to run all four configurations on the same 40 scenes and two prediction draws per scene as the Results table. This gives 80 attempts per configuration.

```powershell
.\.venv\Scripts\python.exe -m pusht ablation `
    --scenes (170..209) `
    --draw-offsets 60000 70000 `
    --max-steps 300 `
    --output-dir results/ablation-reproduction-repeat
```

Compare `results/ablation-reproduction-repeat/summary.json` with the [saved ablation summary](results/ablation-summary.json). To replay the attempts, import `results/ablation-reproduction-repeat/` in the viewer from step 4.

If the fine-tuned checkpoint fails to load, check that step 3 saved `final-tail.pt` to the default location, or use `--checkpoint <path-to-final-tail.pt>` if you saved it elsewhere.

To collect recovery trajectories and fine-tune your own checkpoint, see [Recover failed pushes and prepare training data](reports/cli.md#recover-failed-pushes-and-prepare-training-data) and [Fine-tune and evaluate](reports/cli.md#fine-tune-and-evaluate) in the CLI guide.

## Results

We fine-tuned the policy on expert demonstrations and successful recoveries. We compared all four configurations on 40 scenes held out from fine-tuning, using two matched prediction draws per scene for 80 runs per configuration. A run counted as successful if the block covered more than 95% of the goal within 300 movements. Averages include failed runs, and runtime was measured across multiple sessions. 

| Setup | Successful pushes | Average final coverage | Average model calls | Average runtime |
|---|---:|---:|---:|---:|
| Original model, fixed eight | 46/80 (57.5%) | 90.96% | 29.03 | 143.26 s |
| Original model, adaptive 8/12 | 48/80 (60.0%) | 91.59% | 25.34 | 135.95 s |
| Fine-tuned model, fixed eight | 56/80 (70.0%) | **92.01%** | 27.66 | 136.07 s |
| Fine-tuned model, adaptive 8/12 | **60/80 (75.0%)** | 91.88% | **22.51** | **120.92 s** |

The combined method raised success from **57.5% to 75.0%** and used **22.4% fewer model calls** than the original fixed-eight baseline. It gained 23 successes and lost 9 on matched runs. Adding adaptive execution to the fine-tuned model cut calls by 18.6%.

In future work, I would run more experiments with new starting layouts and different prediction seeds to see how consistently the gains hold.

## How it works

Diffusion Policy uses camera images and pusher positions to plan a sequence of movements. The original baseline executes the first eight movements, then asks the model for a new plan.

### Adaptive execution

After movement 8, the controller can reuse up to four more movements from the same plan if the camera and path checks pass. A separate camera check can trigger early replanning after a confirmed drop in goal coverage.

![Fixed-eight and adaptive execution workflows](course-deliverables/assets/pusht-execution-workflows.png)

### Recovery fine-tuning

We restart from saved states in failed pushes and keep retries that reach the goal. We mix them with expert demonstrations and use that data to fine-tune only the model’s final convolution block.

![Recovery fine-tuning with expert demonstrations and successful retries](course-deliverables/assets/recovery-fine-tuning-workflow.png)

## Credits

This project contributes the adaptive execution controller, the recovery fine-tuning workflow, and the ablation evaluation.

- [Diffusion Policy](https://arxiv.org/abs/2303.04137), the original method by Chi et al.
- [LeRobot](https://github.com/huggingface/lerobot/tree/v0.3.3) provides the Diffusion Policy implementation, [pretrained model](https://huggingface.co/lerobot/diffusion_pusht), and [expert demonstrations](https://huggingface.co/datasets/lerobot/pusht).
- [Gym-PushT](https://github.com/huggingface/gym-pusht) provides the simulator and position controller. The camera monitor reuses its T-block geometry and goal pose. Copyright 2024 The Hugging Face team. All rights reserved. [Upstream license](https://github.com/huggingface/gym-pusht/blob/main/LICENSE)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) provides the SAC implementation for the exploratory comparison.
- [SIME](https://arxiv.org/abs/2505.01396), related work on learning from a policy’s own experience.
- The [NeurIPS LaTeX style file](course-deliverables/final-report/neurips_2026.sty) provides the final report template.

## License

The original project code is licensed under [Apache-2.0](LICENSE). The Hugging Face [dataset](https://huggingface.co/datasets/QihangFeng/pusht-expert-and-recovery) and [checkpoint](https://huggingface.co/QihangFeng/pusht-checkpoints) repositories document their respective license terms.
