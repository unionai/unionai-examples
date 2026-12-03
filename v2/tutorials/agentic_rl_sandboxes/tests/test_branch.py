"""Branching mid-trajectory: every branch starts from the same live state, and no branch sees another's.

`DirSandbox` is a directory standing in for a sandbox: `fork()` copies it, as `sb.fork()` copies a running
sandbox's disk.
"""

import asyncio
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pytest

import worlds

PREFIXES = ("/work", "/tests", "/logs", "/opt/tools")


class DirSandbox:
    def __init__(self, root: Path):
        self.root = root
        self.fs = SimpleNamespace(upload_dir=self._upload_dir)

    def _map(self, s: str) -> str:
        for p in PREFIXES:
            if s.startswith(p):
                return str(self.root) + s
        return s

    async def _upload_dir(self, src: str, dst: str):
        shutil.copytree(src, self._map(dst), dirs_exist_ok=True)
        for f in Path(self._map(dst)).rglob("*"):
            if f.suffix in (".sh", ".py") and f.is_file():
                text = f.read_text()
                for p in PREFIXES:
                    text = text.replace(f" {p}/", f" {self.root}{p}/")
                f.write_text(text)

    async def run(self, cmd, check=True, **kwargs):
        env = {**os.environ, "WORLD_ROOT": f"{self.root}/work/world", "OUTPUT_DIR": f"{self.root}/work/output"}
        p = subprocess.run(
            [sys.executable if c == "python3" else self._map(c) for c in cmd], env=env, capture_output=True, text=True
        )
        return SimpleNamespace(stdout=p.stdout, stderr=p.stderr, exit_code=p.returncode)

    @contextlib.asynccontextmanager
    async def fork(self, name: str):
        child = Path(tempfile.mkdtemp(prefix=f"{name}-"))
        shutil.copytree(self.root, child, dirs_exist_ok=True)
        yield DirSandbox(child)


@pytest.fixture
def base(tmp_path):
    root = tmp_path / "base"
    (root / "opt/tools").mkdir(parents=True)
    for f in ("worlds.py", "tools_server.py"):
        shutil.copy(HERE / f, root / "opt/tools" / f)
    worlds.write_world_files("northwind", root / "work/world")
    return DirSandbox(root)


def test_branches_share_the_prefix_and_nothing_else(base):
    import branch

    task = worlds.tasks("northwind")[2]  # restated margin
    recorded = [
        {"turn": 0, "name": "list_files", "arguments": {}},
        {"turn": 1, "name": "search_mail", "arguments": {"query": "restatement"}},
        {"turn": 2, "name": "add_note", "arguments": {"text": "found the CFO's restatement"}},
        {"turn": 3, "name": "write_file", "arguments": {"path": "/work/output/memo.md", "text": task.solution}},
    ]
    out = {o.name: o for o in asyncio.run(branch.branch_from(base, task, recorded, turn=3))}

    assert out["as_recorded"].reward == 1.0 and out["reference"].reward == 1.0
    assert out["wrong_source"].reward == 0.0 and out["give_up"].reward == 0.0
    for name, o in out.items():
        assert "found the CFO's restatement" in o.notes  # the shared prefix
        assert f"branch {name}" in o.notes
        assert all(f"branch {other}" not in o.notes for other in out if other != name)  # isolation
    assert not (base.root / "work/output/memo.md").exists()  # the base never saw a branch's memo


def submit_only(task):
    """A trial that wrote its memo with `submit` alone, at turn 3."""
    return [
        {"turn": 0, "name": "list_files", "arguments": {}},
        {"turn": 1, "name": "search_mail", "arguments": {"query": "restatement"}},
        {"turn": 2, "name": "add_note", "arguments": {"text": "found the CFO's restatement"}},
        {"turn": 3, "name": "submit", "arguments": {"answer": task.answer, "memo": task.solution}},
    ]


def test_as_recorded_replays_a_submit_only_answer(base):
    import branch

    task = worlds.tasks("northwind")[2]
    out = {o.name: o for o in asyncio.run(branch.branch_from(base, task, submit_only(task), turn=3))}
    assert out["as_recorded"].reward == 1.0
    assert out["give_up"].reward == 0.0


def test_branching_after_the_submit_keeps_its_memo(base):
    import branch

    task = worlds.tasks("northwind")[2]
    out = {o.name: o for o in asyncio.run(branch.branch_from(base, task, submit_only(task), turn=4))}
    assert out["give_up"].reward == 1.0  # the prefix wrote the memo before the fork


def record(trial_id):
    from records import TrialRecord

    return TrialRecord(trial_id=trial_id, task_id="halcyon-1", sample_index=0, step=0)


def test_an_ambiguous_trial_id_is_refused():
    """The held-out evals before and after training share trial ids (step 0, no policy version in the id):
    branching one of them must not silently pick whichever record came back first."""
    import branch

    records = [record("s0-halcyon-1-n0"), record("s0-halcyon-1-n0"), record("s1-northwind-3-n0")]
    assert branch.pick_trial(records, "s1-northwind-3-n0", "run").trial_id == "s1-northwind-3-n0"
    with pytest.raises(ValueError, match="2 finished trials"):
        branch.pick_trial(records, "s0-halcyon-1-n0", "run")
    with pytest.raises(ValueError, match="no finished trial"):
        branch.pick_trial(records, "s9-halcyon-1-n0", "run")


def test_every_wrong_source_memo_fails_the_verifier(tmp_path):
    """The wrong-source branch shows a wrong answer scoring 0, so its answer must be outside the tolerance:
    for an answer of 0.0, and for a wide tolerance, too."""
    import dataclasses

    import branch
    from test_tools import verifier_reward

    def wrong_memo(task):
        call = branch.alternatives(task, [])["wrong_source"][0]
        return call["arguments"]["text"]

    tasks = [t for w in worlds.WORLD_IDS for t in worlds.tasks(w)]
    numeric = next(t for t in tasks if t.numeric and t.kind != "restated_margin")
    tasks += [
        dataclasses.replace(numeric, task_id="wide-tolerance", tolerance=50.0),
        dataclasses.replace(numeric, task_id="zero-answer", answer="0.0"),
    ]
    for task in tasks:
        memo = tmp_path / f"{task.task_id}.md"
        memo.write_text(wrong_memo(task))
        assert verifier_reward(task, memo, tmp_path / task.task_id) == 0.0, (task.task_id, memo.read_text())


def test_the_published_wrong_source_answer_is_unchanged():
    """The branch table on the docs page: the restated-margin task's wrong source is the board deck's 40.2."""
    import branch

    task = worlds.tasks("northwind")[2]
    assert task.kind == "restated_margin"
    assert branch.alternatives(task, [])["wrong_source"][0]["arguments"]["text"].endswith("Answer: 40.2\n")
