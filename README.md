# Adaptive Execution and Self-Imitation-Based Fine-Tuning for Robotic Pushing

In **PushT**, a simulated pusher moves a T-shaped block into a goal outline. We combine an adaptive controller with fine-tuning on successful retries to complete more pushes with fewer calls to Diffusion Policy.

[Explore recorded runs in the interactive demo](https://qihangfeng.github.io/efficient-robotic-pushing-with-diffusion-policy/) · [Read the final report](course-deliverables/final-report/final-report.pdf)

[Getting started](#getting-started) · [Results](#results) · [How it works](#how-it-works) · [Reproduce the experiments](#reproduce-the-experiments) · [Credits](#credits)

## Getting started

To run the original baseline locally, you’ll need Git, Python 3.11, and an NVIDIA GPU with CUDA support. The setup was tested on a GTX 1650 with 4 GB of VRAM and 16 GB of system RAM.

**Install the dependencies in PowerShell.**

```powershell
git clone https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy.git
cd efficient-robotic-pushing-with-diffusion-policy
py -3.11 -m venv .venv-robotics
.\.venv-robotics\Scripts\python.exe -m pip install -r requirements-robotics.txt
```

**Run the baseline on one starting scene.**

```powershell
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HOME = Join-Path (Get-Location) "data\raw\huggingface"
.\.venv-robotics\Scripts\python.exe experiments\feasibility.py `
  --download --seeds 0 --output results\feasibility-repeat\summary.json
```

The first run downloads the public checkpoint (about 1 GB). The script writes `results/feasibility-repeat/summary.json` with the outcome, movement count, model calls, and runtime. Choose a new output path to keep previous results.

## Results

Each setup ran on the same **40 held-out starting scenes** with two prediction seeds per scene, for **80 runs per setup**. A push succeeds if the block covers more than 95% of the goal within 300 movements. The averages include failed runs, and runtime was measured across multiple sessions.

| Setup | Successful pushes | Average final coverage | Average model calls | Average runtime |
|---|---:|---:|---:|---:|
| Original model, fixed eight | 46/80 (57.5%) | 90.96% | 29.03 | 143.26 s |
| Original model, adaptive 8/12 | 48/80 (60.0%) | 91.59% | 25.34 | 135.95 s |
| Fine-tuned model, fixed eight | 56/80 (70.0%) | **92.01%** | 27.66 | 136.07 s |
| Fine-tuned model, adaptive 8/12 | **60/80 (75.0%)** | 91.88% | **22.51** | **120.92 s** |

The combined method raised success from **57.5% to 75.0%** and used **22.4% fewer model calls** than the original fixed-eight baseline. It gained 23 successes and lost 9 on matched runs. Adding adaptive execution to the fine-tuned model cut calls by 18.6%.

## How it works

Diffusion Policy uses camera images and pusher positions to plan a sequence of movements. The original baseline executes the first eight movements, then asks the model for a new plan.

### Adaptive execution

After movement 8, the controller can reuse up to four more movements from the same plan if the camera and path checks pass. A separate camera check can trigger early replanning after a confirmed drop in goal coverage.

![Fixed-eight and adaptive execution workflows](course-deliverables/assets/pusht-execution-workflows.png)

### Recovery fine-tuning

We restart from saved states in failed pushes and keep retries that reach the goal. We mix them with expert demonstrations and use that data to fine-tune only the model’s final convolution block.

![Recovery fine-tuning with expert demonstrations and successful retries](course-deliverables/assets/recovery-fine-tuning-workflow.png)

## Reproduce the experiments

The published runs use the original paths in [the frozen `fc2b5c7` checkout](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5). Run the commands in the guides from that checkout.

1. Prepare the training data and recreate the fine-tuned checkpoint. [Training instructions](reports/recovery-pilot.md#reproduction)
2. Run the original model with both execution rules and the fine-tuned model with adaptive execution. [Confirmation experiment](reports/recovery-confirmation.md#reproduction)
3. Evaluate the fine-tuned model with fixed-eight execution and regenerate the four-configuration comparison. [Ablation instructions](reports/four-configuration-ablation.md#reproduction-and-limits)

The prepared training data and fine-tuned weights are generated locally. The repository includes the [experiment scripts](experiments/), [tests](tests/), and [saved results and protocols](results/README.md).

## Credits

- [Diffusion Policy](https://arxiv.org/abs/2303.04137), the original method by Chi et al.
- [Gym-PushT](https://github.com/huggingface/gym-pusht), the simulator.
- [LeRobot](https://github.com/huggingface/lerobot/tree/v0.3.3), which provides the [pretrained model](https://huggingface.co/lerobot/diffusion_pusht) and [expert demonstrations](https://huggingface.co/datasets/lerobot/pusht).
- [SIME](https://arxiv.org/abs/2505.01396), related work on learning from a policy’s own experience.
