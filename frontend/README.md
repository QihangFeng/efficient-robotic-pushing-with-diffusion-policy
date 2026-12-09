# PushT experiment replay

The demo compares 80 matched pairs from the [original fixed-eight](../results/baseline/) and [fine-tuned adaptive](../results/combined/) evaluations, with 40 starting scenes and two prediction draws per scene. The two featured replays are shown below.

| Scene | Draw offset | Original fixed-eight | Fine-tuned adaptive |
| --- | ---: | --- | --- |
| 173 | 60000 | Movement limit | Success |
| 177 | 70000 | Success | Movement limit |

## Run locally

Use Node.js 22.12 or later and Python 3.11 or later. The exporter uses `.venv` when available and falls back to system Python. Run these commands from the repository root.

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open the local URL printed by Vite. Pick a featured replay or open **Browse all** to filter by outcome and select a scene and draw. Use Play or the movement slider to inspect both runs together. The shorter run holds its final frame.

Use **Speed** to play at 0.25×, 0.5×, 1×, or 2×, where 1× advances 30 recorded movements per second. **Step back** and **Step forward** move both runs together. A **Step size** of 1 moves instantly. Steps of 5 or 10 play through the recorded movements at the selected speed, then pause. The settings carry over when you choose another replay.

Run `npm run build` to type-check and produce a static build under `dist/`. Run `npm run preview` to serve that build locally.

Use **Local replay** to open the same player for your own evaluation results. You can also launch it with `python -m pusht --replay` from the repository root. See the [CLI guide](../reports/cli.md#replay-saved-attempts) for import and export instructions.

## Replay data

The dev and build commands validate the saved traces and generate replay data. The page bundles a small index and fetches only the selected pair. Draws 1 and 2 correspond to offsets 60000 and 70000.

To regenerate or verify the generated files, run these commands from the repository root.

```powershell
npm --prefix frontend run replays
npm --prefix frontend run replays -- --check
```

Frame zero is the starting scene. Each following frame records the state after one movement. Prediction markers identify the first movement using a new plan. Controller decisions are recorded after the movement that triggered them. Coverage is the simulator's recorded overlap with the target. Positions use PushT workspace units and angles are expressed in degrees.
