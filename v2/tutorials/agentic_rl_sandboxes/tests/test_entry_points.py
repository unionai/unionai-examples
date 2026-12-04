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


def script_metadata(path: Path) -> dict | None:
    """The PEP 723 block the repo's test harness reads (CONTRIBUTING.md), or None."""
    import tomllib

    m = re.search(r"^# /// script$\n((?:^#(?: .*)?$\n)+?)^# ///$", path.read_text(), re.M)
    if not m:
        return None
    return tomllib.loads("".join(line[2:] + "\n" for line in m.group(1).splitlines()))


RUNNABLE = sorted(
    p for p in HERE.glob("*.py") if 'if __name__ == "__main__":' in p.read_text() and "flyte.init" in p.read_text()
)


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: p.name)
def test_every_runnable_script_has_pep_723_metadata_naming_one_of_its_tasks(path):
    meta = script_metadata(path)
    assert meta is not None, f"{path.name} has no PEP 723 block"
    assert any(d.startswith("flyte") for d in meta["dependencies"])
    assert re.search(rf"^async def {meta['main']}\(", path.read_text(), re.M), f"{path.name}: no task {meta['main']!r}"


def test_the_harness_skips_branch_which_needs_a_finished_run():
    """`branch_trial` takes a source run and one of its trials: nothing the harness can pass."""
    import json

    for config in ("config.json", "config.github.json"):
        patterns = json.loads((HERE.parents[2] / "test" / config).read_text())["excluded_patterns"]
        assert any(p in str(HERE / "branch.py") and "branch" in p for p in patterns), config


def test_steady_throughput_counts_intervals_between_completions():
    """Completions one minute apart are one a minute: the middle half of 8 is 4 completions, 3 intervals."""
    import concurrency

    assert concurrency.steady_rate([60.0 * i for i in range(8)]) == 1.0
    assert concurrency.steady_rate([60.0 * i for i in range(4)]) == 1.0
    assert concurrency.steady_rate([0.0, 0.0, 0.0, 0.0]) == 0.0
