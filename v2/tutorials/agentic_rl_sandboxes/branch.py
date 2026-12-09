# /// script
# requires-python = "==3.12"
# dependencies = [
#    "flyte==2.15.1",
#    "flyteplugins-union==0.26.2",
#    "harbor==0.27.0",
#    "mcp==2.3.0",
#    "transformers==5.16.1",
#    "anthropic==2.15.0",
#    "httpx==0.29.0",
# ]
# main = "branch_trial"
# params = ""
# ///
"""What if the agent had done something else at turn t? Fork a trial mid-trajectory and find out.

`branch_trial` takes a finished trial, rebuilds its sandbox as it was before turn `t` (a fresh fork of the
world, then the trial's own tool calls up to `t`, which recreate everything they wrote, notes included),
and forks that running sandbox into one copy per alternative. Each copy continues differently and is
scored by the task's verifier in that copy. The copies share everything up to turn `t` and nothing after.

    flyte run --copy-style all branch.py branch_trial --run_name <run> --trial_id s1-northwind-3-n0 --turn 3

The alternatives here are scripted, so the result depends only on the branch point. A policy can drive
each branch the same way the analyst agent drives a trial.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Protocol

import flyte
from flyteplugins.union import sandbox
from pydantic import BaseModel

import worlds
from envs import RUNTIME, cpu_driver_env
from records import TrialRecord
from trial import build_world, finished_trials


class Sandbox(Protocol):
    """What branching needs from a sandbox: commands, files and a fork of the running machine."""

    fs: Any  # files in the sandbox: upload, read, write

    async def run(self, cmd, **kwargs): ...

    def fork(self, name: str): ...


class BranchOutcome(BaseModel):
    name: str
    reward: float
    answer_line: str
    notes: str
    fork_seconds: float


def alternatives(task: worlds.Task, recorded_rest: list[dict]) -> dict[str, list[dict]]:
    """The continuations to try from the branch point, as tool calls."""

    def memo(text: str) -> dict:
        return {"name": "write_file", "arguments": {"path": worlds.MEMO_PATH, "text": text}}

    f = worlds.facts(task.world_id)
    if task.kind in ("restated_margin",):
        wrong = f"Using the board deck's margin for {f.restated_region}.\n\nAnswer: {f.margin(f.restated_region, False):.1f}\n"
    elif task.numeric:  # 10% off, and always outside the tolerance (an answer of 0.0 included)
        answer = float(task.answer)
        off = max(0.1 * abs(answer), 2 * task.tolerance + 1)
        wrong = f"Rough estimate from the report.\n\nAnswer: {answer + off:.1f}\n"
    else:
        wrong = "Best guess.\n\nAnswer: unknown\n"
    return {
        "as_recorded": recorded_rest,
        "reference": [memo(task.solution)],
        "wrong_source": [memo(wrong)],
        "give_up": [],
    }


async def call_tool(session: Sandbox, name: str, arguments: dict) -> str:
    result = await session.run(["python3", worlds.TOOLS_SERVER, "call", name, json.dumps(arguments)], check=False)
    return result.stdout


async def verify(session: Sandbox, task: worlds.Task) -> tuple[float, str]:
    """The task's own verifier, run in this sandbox (as Harbor runs it after an agent stops)."""
    with tempfile.TemporaryDirectory() as tmp:
        d = worlds.write_task_dir(task, Path(tmp))
        await session.fs.upload_dir(str(d / "tests"), "/tests")
    await session.run(["bash", "/tests/test.sh"], check=False)
    reward = json.loads((await session.run(["cat", "/logs/verifier/reward.json"])).stdout)["reward"]
    details = json.loads((await session.run(["cat", "/logs/verifier/details.json"])).stdout)
    return float(reward), details.get("answer_line", "")


async def branch_from(base: Sandbox, task: worlds.Task, calls: list[dict], turn: int) -> list[BranchOutcome]:
    """Replays `calls` before `turn` in `base`, then forks it once per alternative. `submit` is replayed like
    any other call: it writes the memo the verifier scores."""
    for c in [c for c in calls if c["turn"] < turn]:
        await call_tool(base, c["name"], c["arguments"])
    rest = [c for c in calls if c["turn"] >= turn]

    async def one(name: str, steps: list[dict]) -> BranchOutcome:
        t0 = time.monotonic()
        async with base.fork(f"branch-{name.replace('_', '-')}") as branch:
            fork_s = time.monotonic() - t0
            # Each branch leaves a note and reads the notes back at the end: a branch sees only its own note,
            # which shows the copies stop sharing state at the fork.
            await call_tool(branch, "add_note", {"text": f"branch {name}"})
            for s in steps:
                await call_tool(branch, s["name"], s["arguments"])
            reward, answer = await verify(branch, task)
            notes = await call_tool(branch, "read_notes", {})
        return BranchOutcome(name=name, reward=reward, answer_line=answer, notes=notes, fork_seconds=round(fork_s, 2))

    alts = alternatives(task, rest)
    return list(await asyncio.gather(*(one(n, s) for n, s in alts.items())))


class BranchResult(BaseModel):
    trial_id: str
    turn: int
    branches: list[BranchOutcome]


def pick_trial(records: list[TrialRecord], trial_id: str, run_name: str) -> TrialRecord:
    """The one finished trial with this id. A trial id leaves out the policy version, so the held-out evals
    before and after training share theirs: such an id is refused rather than resolved to either."""
    matches = [r for r in records if r.trial_id == trial_id]
    if not matches:
        raise ValueError(f"no finished trial {trial_id} in run {run_name}")
    if len(matches) > 1:
        raise ValueError(
            f"{trial_id} names {len(matches)} finished trials in run {run_name} (the held-out evals before and "
            "after training share trial ids): branch a training trial"
        )
    return matches[0]


@cpu_driver_env.task
async def branch_trial(run_name: str, trial_id: str, turn: int = 3, runtime: Optional[str] = None) -> BranchResult:
    """Forks a finished trial of `run_name` just before `turn` and scores one copy per alternative.

    The base sandbox starts from the trial's world disk and replays the trial's own tool calls up to `turn`;
    `runtime` ("microvm" or "gvisor") defaults to the example's SANDBOX_RUNTIME.
    """
    rec = pick_trial(await finished_trials(run_name), trial_id, run_name)
    task = worlds.get_task(rec.task_id)
    world = await build_world(task.world_id, runtime=runtime or RUNTIME)  # cached: the disk the trial forked
    env = sandbox.SandboxEnvironment(
        name="branch",
        resources=flyte.Resources(cpu=1, memory="2Gi"),
        runtime_class=runtime or RUNTIME,
        max_duration=1200,
    )
    async with env.session(f"branch-base-{trial_id}", volume=world, ready_timeout=300) as base:
        outcomes = await branch_from(base, task, rec.tool_calls, turn)
    for o in outcomes:
        print(f"BRANCH {o.name}: reward {o.reward} fork {o.fork_seconds}s answer {o.answer_line!r}", flush=True)
    return BranchResult(trial_id=trial_id, turn=turn, branches=outcomes)


if __name__ == "__main__":
    flyte.init_from_config(root_dir=Path(__file__).parent)
    run = flyte.with_runcontext(copy_style="all").run(branch_trial, run_name=sys.argv[1], trial_id=sys.argv[2])
    print(run.url)
