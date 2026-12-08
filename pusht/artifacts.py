"""Paths and file I/O shared by the PushT workflows."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
FROZEN_COMMIT = "fc2b5c75a84c84ceba29060da69e60a7f2bb35e5"
CHECKPOINTS_DIR = Path("data/checkpoints")
MODEL_DIR = CHECKPOINTS_DIR / "diffusion-policy" / "original"
EXPERT_DIR = Path("data/expert/hf-v2-a16737f")
TRAINING_DATA_DIR = Path("data/expert-and-recovery")
PUBLISHED_TAIL = CHECKPOINTS_DIR / "diffusion-policy" / "fine-tuned" / "final-tail.pt"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, document):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(document, indent=2, allow_nan=False) + "\n"
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archived_bytes(path):
    result = subprocess.run(
        ["git", "show", f"{FROZEN_COMMIT}:{path}"], cwd=ROOT,
        capture_output=True, check=False,
    )
    if result.returncode:
        raise ValueError(
            f"Cannot read {path} at {FROZEN_COMMIT[:7]}. "
            "Use a checkout with the repository history."
        )
    return result.stdout


@contextmanager
def locked_run(output):
    """Prevent two processes from writing the same run directory."""
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".pusht.lock"
    try:
        with lock.open("x", encoding="utf-8"):
            pass
    except FileExistsError as error:
        raise ValueError(f"Output is locked: {output}. Check for an active run.") from error
    try:
        yield
    finally:
        lock.unlink()


def bind_run(output, protocol):
    path = output / "protocol.json"
    if path.exists():
        if read_json(path) != protocol:
            raise ValueError(f"The saved run uses different options or inputs: {output}")
    elif any(child.name != ".pusht.lock" for child in output.iterdir()):
        raise ValueError(f"Choose a new or empty output directory: {output}")
    else:
        write_json(path, protocol)
