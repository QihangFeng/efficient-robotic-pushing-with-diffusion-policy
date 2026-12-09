"""Run the PushT project from the repository root."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from .artifacts import CHECKPOINTS_DIR, EXPERT_DIR, MODEL_DIR, PUBLISHED_TAIL, TRAINING_DATA_DIR
from .evaluation import ABLATION_DRAWS, ABLATION_SCENES, CONDITIONS, CONTROLLERS


def integer(value):
    result = int(value)
    if not 0 <= result < 2**32:
        raise argparse.ArgumentTypeError("expected an integer from 0 to 4294967295")
    return result


def positive(value):
    result = integer(value)
    if result == 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def output_option(parser, destination):
    parser.add_argument("--output-dir", type=Path, default=Path(destination),
                        help="destination for generated artifacts (default: %(default)s)")


def model_options(parser, download=False):
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                        help="directory containing the pinned original model (default: %(default)s)")
    if download:
        parser.add_argument("--download", action="store_true", help="download missing original model files")


def evaluation_options(parser, scenes, draws, destination):
    model_options(parser, download=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="fine-tuned final-tail.pt checkpoint")
    default_scenes = f"{scenes[0]}-{scenes[-1]}" if len(scenes) > 1 else str(scenes[0])
    parser.add_argument("--scenes", type=integer, nargs="+", default=scenes,
                        help=f"starting scene seeds (default: {default_scenes})",
                        metavar="SEED")
    parser.add_argument("--draw-offsets", type=integer, nargs="+", default=draws,
                        help="prediction seed offsets (default: %(default)s)", metavar="OFFSET")
    parser.add_argument("--max-steps", type=positive, default=300,
                        help="movement limit per episode (default: %(default)s)")
    parser.add_argument("--reuse-from", type=Path, metavar="DIR",
                        help="reuse compatible completed attempts from an earlier evaluation folder")
    output_option(parser, destination)


def evaluate(args):
    from . import evaluation

    if args.command == "evaluate":
        if args.checkpoint and args.policy != "fine-tuned":
            raise ValueError("--checkpoint requires --policy fine-tuned.")
        conditions = ((args.policy, args.controller),)
    else:
        conditions = CONDITIONS
    if args.max_steps > 300:
        raise ValueError("--max-steps must be at most 300.")
    if max(args.scenes) + max(args.draw_offsets) >= 2**32:
        raise ValueError("Scene seed plus draw offset must fit in an unsigned 32-bit integer.")
    return evaluation.run(args.output_dir, args.model_dir, args.download, args.checkpoint or PUBLISHED_TAIL,
                          args.scenes, args.draw_offsets, args.max_steps, conditions, reuse_from=args.reuse_from)


def recover(args):
    from . import recovery

    if args.branch_step is not None and not 1 <= args.branch_step <= 284:
        raise ValueError("--branch-step must leave at least 16 of the 300 movements available.")
    if args.first_seed + args.retries > 2**32:
        raise ValueError("Retry seeds exceed the unsigned 32-bit integer range.")
    if args.checkpoint and args.policy != "fine-tuned":
        raise ValueError("--checkpoint requires --policy fine-tuned.")
    return recovery.run(args.from_run, args.output_dir, args.model_dir,
                        args.branch_step, args.retries, args.first_seed, policy=args.policy,
                        checkpoint=args.checkpoint or PUBLISHED_TAIL, branch_plan=args.branch_plan)


def prepare_data(args):
    from . import dataset

    return dataset.run(args.output_dir, args.recovery_run, args.published,
                       args.validation_scenes, args.expert_dir, train_only=args.train_only,
                       holdout_scenes=args.holdout_scenes)


def fine_tune(args):
    from . import training

    return training.run(args.dataset, args.output_dir, args.model_dir, args.steps)


def train_sac(args):
    from . import sac

    return sac.train(args.output_dir)


def evaluate_sac(args):
    from . import sac

    return sac.evaluate(args.output_dir, args.checkpoint_record, args.scenes)


def open_replay():
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Install Node.js 22.12 or later to run the replay viewer.")
    vite = frontend / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite.is_file():
        raise RuntimeError("Install the replay viewer dependencies with npm --prefix frontend ci.")
    return subprocess.run(
        [node, str(vite), "--host", "127.0.0.1", "--open", "/replay.html"],
        cwd=frontend,
        check=False,
    ).returncode


def make_parser():
    parser = argparse.ArgumentParser(
        prog="python -m pusht",
        usage="%(prog)s --replay | %(prog)s COMMAND [OPTIONS]",
        description=__doc__,
    )
    parser.add_argument("--replay", action="store_true", help="open the local replay viewer")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    single = commands.add_parser("evaluate", help="run one Diffusion Policy configuration")
    single.add_argument("--policy", choices=("original", "fine-tuned"), default="original",
                        help="original or fine-tuned weights (default: %(default)s)")
    single.add_argument("--controller", choices=CONTROLLERS, default="fixed-eight",
                        help="movement execution rule (default: %(default)s)")
    evaluation_options(single, [0], [0], "results/cli-evaluation-repeat")
    single.set_defaults(handler=evaluate)

    ablation = commands.add_parser("ablation", help="compare all four matched Diffusion Policy configurations")
    evaluation_options(ablation, list(ABLATION_SCENES), list(ABLATION_DRAWS), "results/cli-ablation-repeat")
    ablation.set_defaults(handler=evaluate)

    recovery = commands.add_parser("recover", help="retry failed fixed-eight pushes")
    recovery.add_argument("--from-run", type=Path, required=True,
                          help="completed evaluation folder or the published fine-tuned-only results folder")
    recovery.add_argument("--policy", choices=("original", "fine-tuned"), default="original",
                          help="weights used for the saved attempts and retries (default: %(default)s)")
    recovery.add_argument("--checkpoint", type=Path, help="matching fine-tuned final-tail.pt checkpoint")
    branches = recovery.add_mutually_exclusive_group(required=True)
    branches.add_argument("--branch-step", type=positive, help="use this movement number for every failed attempt")
    branches.add_argument("--branch-plan", type=Path, metavar="FILE",
                          help="JSON list of scene, draw, and branch_step for selected failed attempts")
    recovery.add_argument("--retries", type=positive, default=3, help="retries per failure (default: %(default)s)")
    recovery.add_argument("--first-seed", type=integer, default=3000, help="first retry seed (default: %(default)s)")
    model_options(recovery)
    output_option(recovery, "results/cli-recovery-repeat")
    recovery.set_defaults(handler=recover)

    prepare = commands.add_parser("prepare-data", help="combine successful retries and expert demonstrations")
    prepare.add_argument("--recovery-run", type=Path, help="output directory from recover")
    prepare.add_argument("--published", action="store_true", help="include the published recovery dataset")
    split = prepare.add_mutually_exclusive_group()
    split.add_argument("--validation-scenes", nargs="+", type=integer, metavar="SEED",
                       help="hold out these whole scenes from a new recovery dataset")
    split.add_argument("--train-only", action="store_true", help="prepare training examples and skip validation")
    prepare.add_argument("--holdout-scenes", nargs="+", type=integer, required=True, metavar="SEED",
                         help="evaluation scenes excluded from the dataset")
    prepare.add_argument("--expert-dir", type=Path, default=EXPERT_DIR,
                         help="cache for pinned expert files (default: %(default)s)")
    output_option(prepare, TRAINING_DATA_DIR / "cli-dataset")
    prepare.set_defaults(handler=prepare_data)

    training = commands.add_parser("fine-tune", help="fine-tune the final convolution block")
    training.add_argument("--dataset", type=Path, required=True, help="prepared dataset.json")
    training.add_argument("--steps", type=positive, default=600,
                          help="AdamW updates (default: %(default)s)")
    model_options(training)
    output_option(training, CHECKPOINTS_DIR / "diffusion-policy" / "cli-fine-tune")
    training.set_defaults(handler=fine_tune)

    sac = commands.add_parser("sac", help="train or evaluate the visual SAC comparator")
    sac_commands = sac.add_subparsers(dest="sac_command", required=True, metavar="COMMAND")
    sac_train = sac_commands.add_parser("train", help="run the bounded visual SAC training experiment")
    output_option(sac_train, CHECKPOINTS_DIR / "visual-sac" / "cli-training")
    sac_train.set_defaults(handler=train_sac)
    sac_eval = sac_commands.add_parser("evaluate", help="compare SAC with saved fixed-eight attempts")
    sac_eval.add_argument("--checkpoint-record", type=Path, help="movement checkpoint JSON from sac train")
    sac_eval.add_argument("--scenes", nargs="+", type=integer, default=list(ABLATION_SCENES),
                          metavar="SEED", help="comparison scenes (default: 170-209)")
    output_option(sac_eval, "results/cli-sac-evaluation-repeat")
    sac_eval.set_defaults(handler=evaluate_sac)
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.replay == (args.command is not None):
        parser.error("choose either --replay or a command")
    for option in ("scenes", "draw_offsets", "validation_scenes", "holdout_scenes"):
        values = getattr(args, option, None)
        if values and len(set(values)) != len(values):
            parser.error(f"--{option.replace('_', '-')} must contain distinct values.")

    try:
        if args.replay:
            code = open_replay()
            if code:
                parser.exit(code)
            return
        result = args.handler(args)
    except (AssertionError, ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {str(error) or type(error).__name__}\n")
    except KeyboardInterrupt:
        if args.replay:
            parser.exit(130)
        parser.exit(130, "Interrupted. Completed records have been preserved.\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
