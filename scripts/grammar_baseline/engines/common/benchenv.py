"""Locations shared by the engine benches. Defaults are relative to the repository; environment variables override.

    ENGINES_INPUTS   generated inputs (make_inputs.py writes them)      default: engines/inputs   (git-ignored)
    ENGINES_LIBS     per-engine installs made with `pip --target`        default: engines/libs     (git-ignored)
    ENGINES_RUNS     results of new runs and their stderr logs          default: engines/runs     (git-ignored)

Per-engine install directories (each defaults to a folder under ENGINES_LIBS, see README.md):
    XGRAMMAR_023_DIR XGRAMMAR_025_DIR XGRAMMAR_026_DIR XGRAMMAR_029_DIR XGRAMMAR_029P_DIR XGRAMMAR_029C_DIR
    LLGUIDANCE_DIR KBNF_DIR LLAMACPP_DIR LLAMACPP_GGUF

The engine folders are named after the engines (xgrammar/, llguidance/, kbnf/), so `engines/` itself must never be on
sys.path: a folder without __init__.py there would be importable as a namespace package of the same name.
"""
import os
import sys

COMMON = os.path.dirname(os.path.abspath(__file__))
ENGINES = os.path.dirname(COMMON)
REPO = os.path.abspath(os.path.join(ENGINES, "..", "..", ".."))
REPO_SRC = os.path.join(REPO, "src")
GRAMMAR_BASELINE = os.path.join(REPO, "scripts", "grammar_baseline")

INPUTS = os.environ.get("ENGINES_INPUTS") or os.path.join(ENGINES, "inputs")
LIBS = os.environ.get("ENGINES_LIBS") or os.path.join(ENGINES, "libs")
RUNS = os.environ.get("ENGINES_RUNS") or os.path.join(ENGINES, "runs")


def lib_dir(env_var, default_name):
    """Install directory of one engine build: $env_var if set, else ENGINES_LIBS/default_name."""
    return os.environ.get(env_var) or os.path.join(LIBS, default_name)


def add_repo_paths():
    """Make utils.* (repo src/), scaling_test (scripts/grammar_baseline/) and memmeter (engines/common/) importable."""
    for p in (GRAMMAR_BASELINE, REPO_SRC, COMMON):
        if p not in sys.path:
            sys.path.insert(0, p)


def prepend_lib(path):
    """Put an engine install directory first on sys.path (before the environment's site-packages)."""
    if path and os.path.isdir(path):
        sys.path[:] = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(path)]
        sys.path.insert(0, path)
        return True
    return False


def resolve_input(arg):
    """--input value: a path, or a size such as 2500 meaning ENGINES_INPUTS/input_2500.json."""
    if arg.isdigit():
        return os.path.join(INPUTS, f"input_{arg}.json")
    return arg
