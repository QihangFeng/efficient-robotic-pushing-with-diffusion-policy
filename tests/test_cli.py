"""Regression checks for the unified PushT entry point."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pusht.__main__ import main, make_parser
from pusht import evaluation
from pusht.artifacts import bind_run, locked_run, read_json, sha256, write_json
from pusht.dataset import recovery_sources
from pusht.evaluation import ABLATION_DRAWS, ABLATION_SCENES, CONDITIONS, schedule


class CLIOptionsTest(unittest.TestCase):
    def test_default_and_combined_evaluation_use_the_same_entry_point(self):
        with patch("pusht.evaluation.run", return_value={}) as run, redirect_stdout(io.StringIO()):
            main(["evaluate"])
            self.assertEqual(run.call_args.args[-1], (("original", "fixed-eight"),))
            main(["evaluate", "--policy", "fine-tuned", "--controller", "adaptive",
                  "--checkpoint", "new-tail.pt"])
            self.assertEqual(run.call_args.args[3], Path("new-tail.pt"))
            self.assertEqual(run.call_args.args[-1], (("fine-tuned", "adaptive"),))

    def test_published_ablation_defaults_match_all_four_conditions(self):
        args = make_parser().parse_args(["ablation"])
        self.assertEqual(tuple(args.scenes), ABLATION_SCENES)
        self.assertEqual(tuple(args.draw_offsets), ABLATION_DRAWS)
        self.assertEqual(args.max_steps, 300)
        items = list(schedule(args.scenes, args.draw_offsets, CONDITIONS))
        actual = {(row["scene"], row["draw"], row["policy"], row["controller"]) for row in items}
        expected = {(scene, draw, policy, controller)
                    for scene in ABLATION_SCENES for draw in ABLATION_DRAWS for policy, controller in CONDITIONS}
        self.assertEqual(len(items), 320)
        self.assertEqual(actual, expected)

    def test_ablation_passes_the_reuse_folder_to_the_evaluator(self):
        with patch("pusht.evaluation.run", return_value={}) as run, redirect_stdout(io.StringIO()):
            main(["ablation", "--reuse-from", "results/example"])
        self.assertEqual(run.call_args.kwargs["reuse_from"], Path("results/example"))

    def test_recover_passes_per_attempt_plan_and_matching_weights(self):
        with patch("pusht.recovery.run", return_value={}) as run, redirect_stdout(io.StringIO()):
            main(["recover", "--from-run", "results/fine-tuned-only", "--policy", "fine-tuned",
                  "--branch-plan", "branches.json", "--checkpoint", "tail.pt"])
        self.assertIsNone(run.call_args.args[3])
        self.assertEqual(run.call_args.kwargs, {"policy": "fine-tuned", "checkpoint": Path("tail.pt"),
                                                "branch_plan": Path("branches.json")})

    def test_prepare_data_requires_and_passes_explicit_holdout_scenes(self):
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as rejected:
            make_parser().parse_args(["prepare-data", "--published"])
        self.assertEqual(rejected.exception.code, 2)
        self.assertIn("--holdout-scenes", errors.getvalue())
        with patch("pusht.dataset.run", return_value={}) as run, redirect_stdout(io.StringIO()):
            main(["prepare-data", "--published", "--holdout-scenes", "600", "601"])
        self.assertEqual(run.call_args.kwargs["holdout_scenes"], [600, 601])


class RunArtifactsTest(unittest.TestCase):
    def test_lock_and_protocol_protect_an_existing_run(self):
        with TemporaryDirectory() as name:
            output = Path(name)
            with locked_run(output):
                bind_run(output, {"scenes": [2, 3]})
                with self.assertRaisesRegex(ValueError, "locked"):
                    with locked_run(output):
                        self.fail("Two writers acquired the same output directory.")
            with locked_run(output):
                bind_run(output, {"scenes": [2, 3]})
                with self.assertRaisesRegex(ValueError, "different options"):
                    bind_run(output, {"scenes": [4, 5]})

    def test_ablation_reuses_the_combined_attempt_and_collects_the_missing_three(self):
        from pusht.diffusion import rollout

        collected = []

        def collect(policy, scene, draw, method, directory, max_steps, *, policy_label):
            sidecar = directory / (rollout.stem(scene, draw, method) + ".json")
            if sidecar.exists():
                return read_json(sidecar)
            collected.append((directory.name, policy_label, method))
            directory.mkdir(parents=True)
            trace = sidecar.with_suffix(".trace.json.gz")
            trace.write_bytes(b"saved trace")
            trial = {"scene": scene, "draw": draw, "method": method, "initial": {"coverage": 0.0},
                     "trace_sha256": sha256(trace), "success": False, "final_coverage": .2,
                     "model_queries": 1, "wall_seconds": 2.0}
            write_json(sidecar, trial)
            return trial

        combined = CONDITIONS[-1:]
        with (
            TemporaryDirectory() as name,
            patch.object(evaluation, "model_files", return_value={"weights_sha256": "original"}),
            patch.object(evaluation, "checkpoint_digest", return_value="fine-tuned"),
            patch.object(evaluation, "version", return_value="test"),
            patch.object(rollout, "collect", side_effect=collect),
            patch.object(rollout, "verify_trial") as verify,
            patch.object(rollout.adaptive, "load_policy", return_value=(object(), None)),
            patch.object(rollout.adaptive, "states_match", return_value=True),
            patch.object(rollout.torch.cuda, "is_available", return_value=True),
            patch.object(rollout.torch, "set_num_threads"),
            patch("pusht.diffusion.training.tail_state"),
            patch("pusht.diffusion.training.read_tail"),
            patch("pusht.diffusion.training.load_tail"),
            redirect_stdout(io.StringIO()) as log,
        ):
            root = Path(name)
            source, output = root / "example", root / "ablation-example"
            options = (root, False, root / "final-tail.pt", [5], [100], 300)
            evaluation.run(source, *options, combined)
            source_record = next((source / "fine-tuned-adaptive").glob("*.json"))
            source_bytes = source_record.read_bytes()
            legacy = read_json(source / "protocol.json")
            legacy["cli_sha256"] = next(iter(evaluation.LEGACY_EVALUATOR_HASHES))
            legacy["sources"]["rollout.py"] = evaluation.LOGGING_ROLLOUT_HASHES[0]
            write_json(source / "protocol.json", legacy)

            collected.clear()
            evaluation.run(source, *options, combined)
            self.assertEqual(collected, [])
            with self.assertRaisesRegex(ValueError, "different options"):
                evaluation.run(source, *options, CONDITIONS)

            evaluation.run(output, *options, CONDITIONS, reuse_from=source)
            self.assertEqual(collected, [
                ("original-fixed-eight", "baseline", "fixed8"),
                ("original-adaptive", "baseline", "adaptive12"),
                ("fine-tuned-fixed-eight", "fine-tuned", "fixed8"),
            ])
            message = "baseline-fixed-eight, scene 5, draw 100: 20.00%, 1 calls"
            divider = "=" * len(message)
            self.assertIn(f"{divider}\n{message}\n{divider}\n", log.getvalue())
            verify.assert_called_once_with(read_json(source_record), source_record.parent, [5], [100], 300)
            self.assertEqual(len(read_json(output / "summary.json")["records"]), 4)
            self.assertEqual((output / source_record.relative_to(source)).read_bytes(), source_bytes)
            self.assertEqual(source_record.read_bytes(), source_bytes)

            collected.clear()
            evaluation.run(output, *options, CONDITIONS)
            self.assertEqual(collected, [])


class RecoveryDatasetTest(unittest.TestCase):
    def test_new_recovery_data_uses_whole_scenes_and_only_successes(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            attempts = [{"scene": scene, "success": success, "total_actions": 20}
                        for scene, success in ((2, True), (2, True), (4, True), (7, False))]
            write_json(root / "recoveries.json", {"complete": True, "attempts": attempts})
            rows = recovery_sources(root, None, holdout_scenes=ABLATION_SCENES)
            self.assertEqual([(row[1], row[2]) for row in rows],
                             [("train", 2), ("train", 2), ("validation", 4)])

    def test_new_recovery_data_cannot_use_the_ablation_scenes(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            attempts = [{"scene": scene, "success": True} for scene in (2, 170)]
            write_json(root / "recoveries.json", {"complete": True, "attempts": attempts})
            with self.assertRaisesRegex(ValueError, "held out"):
                recovery_sources(root, None, holdout_scenes=ABLATION_SCENES)

    def test_training_only_can_use_earlier_ablation_with_explicit_new_holdout(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            attempts = [{"scene": scene, "success": True, "total_actions": 20} for scene in (172, 174)]
            write_json(root / "recoveries.json", {"complete": True, "attempts": attempts})
            rows = recovery_sources(root, None, train_only=True, holdout_scenes=range(600, 640))
            self.assertEqual([(row[1], row[2]) for row in rows], [("train", 172), ("train", 174)])
            attempts.append({"scene": 600, "success": True, "total_actions": 20})
            write_json(root / "recoveries.json", {"complete": True, "attempts": attempts})
            with self.assertRaisesRegex(ValueError, "held out.*600"):
                recovery_sources(root, None, train_only=True, holdout_scenes=range(600, 640))


if __name__ == "__main__":
    unittest.main()
