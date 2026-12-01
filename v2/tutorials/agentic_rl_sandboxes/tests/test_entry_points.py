"""The command-line entry points: a mistyped command prints usage and launches nothing, and the judge's
secret name defaults to the one the README creates."""

import importlib
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


@pytest.fixture
def no_launch(monkeypatch):
    """Fails the test if anything would reach the cluster."""
    import flyte

    def refuse(*args, **kwargs):
        raise AssertionError("tried to launch a run")

    monkeypatch.setattr(flyte, "init_from_config", refuse)
    monkeypatch.setattr(flyte, "with_runcontext", refuse)
    monkeypatch.setattr(flyte, "rerun", refuse, raising=False)


@pytest.mark.parametrize("argv", [["fork"], ["fork", "a", "b"], ["frok", "run-1"]])
def test_ops_usage_errors_launch_nothing(argv, no_launch, capsys):
    import ops

    assert ops.main(argv) != 0
    assert "usage" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("argv", [["report"], ["reprot", "run-1"]])
def test_concurrency_usage_errors_launch_nothing(argv, no_launch, capsys):
    import concurrency

    assert concurrency.main(argv) != 0
    assert "usage" in capsys.readouterr().err.lower()


def test_judge_secret_defaults_to_the_name_the_readme_creates(monkeypatch):
    created = re.search(r"flyte create secret (\S+)", (HERE / "README.md").read_text()).group(1)
    monkeypatch.delenv("JUDGE_SECRET", raising=False)
    import envs

    assert importlib.reload(envs).JUDGE_SECRET == created
