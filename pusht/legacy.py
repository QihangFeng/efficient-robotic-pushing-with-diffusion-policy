"""Load reusable routines from research scripts that use sibling imports."""

from importlib import import_module
import sys

from .artifacts import ROOT


def experiment_module(name):
    directory = str(ROOT / "experiments")
    sys.path.insert(0, directory)
    try:
        return import_module(name)
    finally:
        sys.path.remove(directory)
