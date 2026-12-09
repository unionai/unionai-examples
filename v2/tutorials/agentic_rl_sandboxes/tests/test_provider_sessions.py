"""The provider opens at most one sandbox session per trial attempt, and closes what it opened.

A full cluster refuses sessions. If the provider retried refused opens itself, and Flyte retried the trial
on top, one trial could leave many sessions queued. Here `start` is called once per attempt, as Flyte's
retries call it, against a sandbox environment that refuses every open, then against one that works.
"""

import asyncio
import contextlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flyteplugins.union import sandbox
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

import harbor_union


class FakeEnv:
    opened: list[str] = []
    closed: list[str] = []
    refuse = True

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @contextlib.asynccontextmanager
    async def session(self, name, **kwargs):
        FakeEnv.opened.append(name)
        if FakeEnv.refuse:
            raise sandbox.SandboxSessionError(f"session {name} was refused: no node has room")
        try:
            yield object()
        finally:
            FakeEnv.closed.append(name)


def make_env(tmp_path) -> harbor_union.UnionSandboxEnvironment:
    harbor_union.register_world("w", object())
    return harbor_union.UnionSandboxEnvironment(
        environment_dir=tmp_path,
        environment_name="t",
        session_id="trial-1__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(),
        world="w",
    )


@pytest.fixture(autouse=True)
def fake_sandbox(monkeypatch):
    FakeEnv.opened, FakeEnv.closed, FakeEnv.refuse = [], [], True
    monkeypatch.setattr(sandbox, "SandboxEnvironment", FakeEnv)
    monkeypatch.setattr(harbor_union.UnionSandboxEnvironment, "ensure_dirs", lambda self, *a, **k: asyncio.sleep(0))


def test_one_session_per_attempt_when_every_open_is_refused(tmp_path):
    attempts = 3  # train.trial has retries=2
    for _ in range(attempts):
        env = make_env(tmp_path)
        with pytest.raises(harbor_union.InfrastructureError):
            asyncio.run(env.start(force_build=False))
        assert env.session is None
    assert len(FakeEnv.opened) == attempts


def test_a_started_session_is_closed_on_stop(tmp_path):
    FakeEnv.refuse = False
    env = make_env(tmp_path)

    async def go():
        await env.start(force_build=False)
        await env.stop(delete=True)

    asyncio.run(go())
    assert FakeEnv.opened == FakeEnv.closed and len(FakeEnv.opened) == 1


# --- exec: a command runs in its working directory or not at all ------------------------------------------


class LocalSession:
    """Runs the provider's bash command on this machine, as the sandbox would."""

    async def run(self, argv, env=None, timeout=None, check=False):
        import subprocess
        from types import SimpleNamespace

        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return SimpleNamespace(stdout=p.stdout, stderr=p.stderr, exit_code=p.returncode, timed_out=False)


@pytest.mark.parametrize("command", ["touch a; touch b", "touch a\ntouch b", "touch a || touch b"])
def test_a_command_whose_directory_is_missing_runs_nowhere(tmp_path, monkeypatch, command):
    """`cd <dir> && a; b` would run `b` in whatever directory the shell started in."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    env = make_env(tmp_path)
    env.session = LocalSession()
    result = asyncio.run(env.exec(command, cwd=str(tmp_path / "missing")))
    assert result.return_code != 0
    assert list(elsewhere.iterdir()) == []


def test_a_command_runs_in_its_directory(tmp_path):
    env = make_env(tmp_path)
    env.session = LocalSession()
    (tmp_path / "work").mkdir()
    result = asyncio.run(env.exec("touch a; pwd", cwd=str(tmp_path / "work")))
    assert result.return_code == 0 and result.stdout.strip() == str((tmp_path / "work").resolve())
    assert (tmp_path / "work" / "a").exists()
