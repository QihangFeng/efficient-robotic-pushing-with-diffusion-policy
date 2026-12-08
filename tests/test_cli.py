"""Regression checks for the unified PushT entry point."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pusht.__main__ import main, make_parser
from pusht.artifacts import bind_run, locked_run, write_json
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


class RecoveryDatasetTest(unittest.TestCase):
    def test_new_recovery_data_uses_whole_scenes_and_only_successes(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            attempts = [{"scene": scene, "success": success, "total_actions": 20}
                        for scene, success in ((2, True), (2, True), (4, True), (7, False))]
            write_json(root / "recoveries.json", {"complete": True, "attempts": attempts})
            rows = recovery_sources(root, None)
            self.assertEqual([(row[1], row[2]) for row in rows],
                             [("train", 2), ("train", 2), ("validation", 4)])

    def test_new_recovery_data_cannot_use_the_ablation_scenes(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            attempts = [{"scene": scene, "success": True} for scene in (2, 170)]
            write_json(root / "recoveries.json", {"complete": True, "attempts": attempts})
            with self.assertRaisesRegex(ValueError, "held out"):
                recovery_sources(root, None)


if __name__ == "__main__":
    unittest.main()
