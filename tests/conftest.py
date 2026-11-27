import sys
from pathlib import Path

import pytest

# Make `utils` importable without the editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="Run the slow (long-input) tests.")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-input scaling tests, run with --runslow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow; run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
