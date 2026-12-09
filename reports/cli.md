# PushT CLI guide

Use `python -m pusht` from the repository root to evaluate policies, prepare recovery training data, fine-tune Diffusion Policy, and run the visual SAC comparison. Set up the Python 3.11 CUDA environment from [Getting started](../README.md#getting-started).

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pusht --help
& $py -m pusht evaluate --download
```

`evaluate --download` runs the original fixed-eight baseline on scene 0. It downloads the pinned original checkpoint if needed and writes the run to `results/cli-evaluation-repeat/`. Run any command with `--help` to see its options.

Reusable Diffusion Policy and visual SAC code lives in [`pusht/`](../pusht/). Browse the [saved results by method](../results/README.md). The original research runners and their path-bound evidence are in the [frozen `fc2b5c7` checkout](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5). Earlier [development studies](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/bf74d80af467ae2ec3cd07ae7a252f403f8950fd/experiments/development) are also in Git history.

## Evaluate Diffusion Policy

Choose the model and execution rule independently with `evaluate`.

| Configuration | Options |
|---|---|
| Original baseline | `--policy original --controller fixed-eight` (default) |
| Adaptive execution | `--policy original --controller adaptive` |
| Fine-tuning | `--policy fine-tuned --controller fixed-eight` |
| Combined method | `--policy fine-tuned --controller adaptive` |

```powershell
& $py -m pusht evaluate --controller adaptive --scenes 2 3 --output-dir results/adaptive-repeat
& $py -m pusht evaluate --policy fine-tuned --controller adaptive --output-dir results/combined-repeat
```

Use `ablation` to evaluate all four configurations on matched scenes and prediction seeds.

```powershell
& $py -m pusht ablation --download
```

With the defaults, `ablation` runs scenes 170–209 with prediction offsets 60000 and 70000. It saves 80 attempts per configuration. A push succeeds when true goal coverage exceeds 95% within 300 movements. The summary includes mean coverage, model calls, runtime, paired gains and losses, and confidence intervals that resample whole scenes after averaging the two draws.

| Option | Meaning |
|---|---|
| `--model-dir DIR` | Directory containing the original configuration and weights. Defaults to `data/checkpoints/diffusion-policy/original/`. |
| `--download` | Fetch missing files for the pinned original checkpoint. |
| `--checkpoint FILE` | Fine-tuned `final-tail.pt` to load on top of the original model. Defaults to the local published checkpoint at `data/checkpoints/diffusion-policy/fine-tuned/final-tail.pt`. With `evaluate`, use it with `--policy fine-tuned`. |
| `--scenes SEED ...` | Space-separated scene seeds. `evaluate` defaults to 0. |
| `--draw-offsets OFFSET ...` | Each prediction seed equals its scene seed plus the offset. `evaluate` defaults to 0. |
| `--max-steps N` | Movement limit from 1 to 300. Short limits are useful for smoke checks. |
| `--reuse-from DIR` | Read compatible completed attempts from an earlier `evaluate` or `ablation` output folder. |
| `--output-dir DIR` | Output path. `ablation` defaults to `results/cli-ablation-repeat/`. |

Each attempt has a JSON record and compressed trajectory. Run the same command again with the same output directory to verify and reuse completed attempts. Choose a new output directory when changing settings. The [frozen checkout](https://github.com/QihangFeng/efficient-robotic-pushing-with-diffusion-policy/tree/fc2b5c75a84c84ceba29060da69e60a7f2bb35e5) preserves the exact publication records and original verification commands.

To reuse the README's combined attempt for an ablation, point `--reuse-from` at its folder and give the ablation a separate output folder.

```powershell
.\.venv\Scripts\python.exe -m pusht ablation `
    --scenes 5 `
    --draw-offsets 100 `
    --reuse-from results/example `
    --output-dir results/ablation-example
```

PushT checks the saved attempt and its model, controller, scene, draw offset, movement limit, and software versions. It copies verified matches to the output folder and runs the missing configurations. Reused attempts keep their recorded runtimes.

## Replay saved attempts

Install the viewer dependencies once with Node.js 22.12 or later, then start the viewer from the repository root.

```powershell
npm --prefix frontend ci
.\.venv\Scripts\python.exe -m pusht --replay
```

Choose **Import from local** and select an output folder from `evaluate` or `ablation`. Pick an attempt by scene, draw offset, and configuration.

The browser reads the selected files locally. Press Ctrl+C in the terminal to stop the viewer.

## Recover failed pushes and prepare training data

Collect original fixed-eight attempts on development scenes, replay the prefix of each failed attempt to a saved movement, and sample new continuations from that state.

```powershell
& $py -m pusht evaluate --scenes 2 3 4 6 7 15 16 18 --output-dir results/discovery-repeat
& $py -m pusht recover --from-run results/discovery-repeat --branch-step 120
& $py -m pusht prepare-data `
    --recovery-run results/cli-recovery-repeat `
    --holdout-scenes (170..209)
```

| Option | Meaning |
|---|---|
| `recover --from-run DIR` | Completed 300-movement Diffusion Policy evaluation, or the published `results/fine-tuned-only/` folder. |
| `recover --policy` / `--checkpoint FILE` | Use the saved attempt's weights for retries. The default policy is `original`. For `fine-tuned`, the default is the published final layer. |
| `recover --branch-step N` | Resume every failed attempt after movement `N`, between 1 and 284. Each attempt restores its own state and observation history. |
| `recover --branch-plan FILE` | Select failed attempts and give each one its own `branch_step` in a JSON list. Use each scene and draw pair once. |
| `recover --retries N` / `--first-seed N` | Number of continuations per failed attempt and first retry seed. Defaults are 3 and 3000. |
| `recover --model-dir DIR` | Original checkpoint directory. Use the same configuration and weights as the baseline input. |
| `recover --output-dir DIR` | New directory for recovery records and traces. Defaults to `results/cli-recovery-repeat/`. |
| `prepare-data --recovery-run DIR` | Include successful retries from this recovery run. Combine with `--published` to keep the existing recovery data. |
| `prepare-data --validation-scenes SEED ...` | Use these whole scenes for validation. By default the highest-numbered quarter of newly recovered scenes, rounded down with a minimum of one, goes to validation. |
| `prepare-data --train-only` | Include the existing training split and put every new successful retry in training. `fine-tune` skips validation when it reads this manifest. |
| `prepare-data --holdout-scenes SEED ...` | Required. List the evaluation scenes to exclude from the dataset. |
| `prepare-data --expert-dir DIR` | Defaults to `data/expert/hf-v2-a16737f/`. The command fetches missing expert files and uses episodes 0–63 for training and 64–79 for validation. |
| `prepare-data --output-dir DIR` | New directory for replayed RGB, pusher positions, targets, and `dataset.json`. Defaults to `data/expert-and-recovery/cli-dataset/`. |

Use `--published` by itself to rebuild the original recovery dataset from Git history with its published split.

```powershell
& $py -m pusht prepare-data `
    --published `
    --holdout-scenes (170..209)
```

### Collect from the earlier ablation and train without validation

Save a branch plan as `recovery-branches.json`. Each branch step is the last recorded movement before the retry.

```json
[
  { "scene": 172, "draw": 60000, "branch_step": 160 },
  { "scene": 174, "draw": 70000, "branch_step": 200 }
]
```

```powershell
python -m pusht recover `
    --from-run results/fine-tuned-only `
    --policy fine-tuned `
    --branch-plan recovery-branches.json `
    --output-dir results/expanded-recovery-repeat

python -m pusht prepare-data `
    --published `
    --recovery-run results/expanded-recovery-repeat `
    --train-only `
    --holdout-scenes (600..639) `
    --output-dir data/expert-and-recovery/expanded-training

python -m pusht fine-tune `
    --dataset data/expert-and-recovery/expanded-training/dataset.json `
    --steps 600 `
    --output-dir data/checkpoints/diffusion-policy/expanded-recovery
```

This uses the earlier ablation as recovery development data and keeps scenes 600–639 for evaluation. Dataset preparation keeps the original training split and adds the successful retries. Fine-tuning starts from the original model and saves the final layer after 600 updates.

## Fine-tune and evaluate

```powershell
& $py -m pusht fine-tune --dataset data/expert-and-recovery/cli-dataset/dataset.json
$tail = "data/checkpoints/diffusion-policy/cli-fine-tune/checkpoint/final-tail.pt"
& $py -m pusht ablation --checkpoint $tail --output-dir results/custom-ablation-repeat
```

`fine-tune --dataset FILE` reads a prepared manifest. `--steps N` sets the AdamW update budget, which defaults to 600. Each update uses two expert windows and two recovery windows. Only the final convolution block is trained. `--model-dir DIR` selects the original model directory and `--output-dir DIR` defaults to `data/checkpoints/diffusion-policy/cli-fine-tune/`. The command saves `training.json` and `checkpoint/final-tail.pt`. Restart an interrupted run with the same inputs and options to resume from its latest saved training boundary.

## Run visual SAC

Install the SAC packages into their isolated dependency directory once.

```powershell
& $py -m pip install --no-deps --target tmp/visual-sac-deps -r requirements-visual-sac.txt
& $py -m pusht sac train
& $py -m pusht sac evaluate
```

`sac train` runs the bounded research protocol with up to 100,000 movements and checkpoints at 25,000, 50,000, and 100,000. Its time, resource, and development-progress checks can stop it earlier. `--output-dir DIR` selects a new directory and defaults to `data/checkpoints/visual-sac/cli-training/`. It saves checkpoint ZIPs and their JSON records.

`sac evaluate` defaults to the published checkpoint at `data/checkpoints/visual-sac/movements-100000.zip`. Use `--checkpoint-record FILE` to evaluate a checkpoint from a new run. It evaluates SAC once per scene and compares it with both saved fixed-eight draws for each matched scene. Use a Git clone with history so the command can verify the baseline traces against the frozen confirmation records. Use `--scenes SEED ...` for a subset of 170–209 and `--output-dir DIR` for a new destination. The default destination is `results/cli-sac-evaluation-repeat/`.

```powershell
& $py -m pusht sac evaluate --scenes 170 171 --output-dir results/sac-smoke-repeat
```
