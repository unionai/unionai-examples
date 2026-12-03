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
# main = "concurrency"
# params = "trials=16 in_flight=8"
# ///
"""The trial tier under load: many trials at once, each in its own sandbox forked from a world disk.

The policy is scripted (no GPU, no judge), so this measures only what Union adds around a trial: starting a
sandbox on a fork of the world, running the tools and the verifier in it, and retrying what fails.

    flyte run --copy-style all concurrency.py concurrency --trials 256 --in_flight 40
    python concurrency.py report <run-name>      # attempts and sandbox sessions per trial, from the run

`in_flight` caps how many trials run at once. Size it to the sandbox capacity of your microVM node pool:
past it, sessions queue for a node, and a session that waits longer than the provider's `ready_timeout`
fails the attempt.
"""

from __future__ import annotations

import asyncio
import collections
import statistics
import sys
import time
from pathlib import Path

import flyte
import flyte.remote
from pydantic import BaseModel

import worlds
from envs import TRAIN_WORLDS, cpu_driver_env
from records import Rubric, TrialOutcome, TrialSpec, trial_seed
from trial import build_all_worlds, finished_trials, trial_and_judge, world_of


class ConcurrencyResult(BaseModel):
    trials: int
    in_flight: int
    finished: int
    lost: int
    failures: dict[str, int]  # failure kind -> count, for trials that came back with a failure
    sandbox_submit_s: dict[str, float]
    sandbox_ready_s: dict[str, float]  # enqueue until a node reported the sandbox's address: lease, fork, boot
    sandbox_connect_s: dict[str, float]
    trial_s: dict[str, float]
    trials_per_minute_steady: float
    wall_s: float


def steady_rate(done_at: list[float]) -> float:
    """Trials a minute at steady state: over the middle half of completions, away from the ramp-up and the
    tail. `done_at` is each completion's time in seconds. n completions span n - 1 intervals."""
    done = sorted(done_at)
    a, b = len(done) // 4, (3 * len(done)) // 4
    if b - a < 2 or done[b - 1] <= done[a]:
        return 0.0
    return round((b - a - 1) / ((done[b - 1] - done[a]) / 60), 1)


def percentiles(v: list[float]) -> dict[str, float]:
    """Median, 95th percentile, maximum and count."""
    if not v:
        return {}
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]  # noqa: E731
    return {"p50": round(statistics.median(v), 2), "p95": round(q(0.95), 2), "max": round(v[-1], 2), "n": len(v)}


@cpu_driver_env.task
async def concurrency(trials: int = 256, in_flight: int = 40, run_seed: int = 0) -> ConcurrencyResult:
    built = await build_all_worlds()
    tasks = [t for w in TRAIN_WORLDS for t in worlds.tasks(w)]
    specs = [
        TrialSpec(
            task_id=tasks[i % len(tasks)].task_id,
            sample_index=i // len(tasks),
            step=0,
            policy_version=f"load-{run_seed}",
            seed=trial_seed(run_seed, 0, tasks[i % len(tasks)].task_id, i),
        )
        for i in range(trials)
    ]
    slots = asyncio.Semaphore(in_flight)
    done_at: list[float] = []
    t0 = time.monotonic()

    async def one(spec: TrialSpec):
        async with slots:
            out = await trial_and_judge(spec, built[world_of(spec.task_id)], Rubric(), scripted=True, use_judge=False)
            done_at.append(time.monotonic() - t0)
            return out

    results = await asyncio.gather(*(one(s) for s in specs), return_exceptions=True)
    wall = time.monotonic() - t0
    outs = [o for o in results if isinstance(o, TrialOutcome)]
    failures: dict[str, int] = {}
    for o in outs:
        if o.failure:
            failures[o.failure] = failures.get(o.failure, 0) + 1
    for r in results:
        if isinstance(r, BaseException):
            failures[type(r).__name__] = failures.get(type(r).__name__, 0) + 1

    # The trial records hold the sandbox's own start timings; read them back from this run's trial actions.
    records = await finished_trials(flyte.ctx().action.run_name)
    st = [r.sandbox_startup for r in records if r.sandbox_startup]
    steady = steady_rate(done_at)
    return ConcurrencyResult(
        trials=trials,
        in_flight=in_flight,
        finished=len(outs),
        lost=trials - len(outs),
        failures=failures,
        sandbox_submit_s=percentiles([s["submit"] for s in st]),
        sandbox_ready_s=percentiles([s["ready"] for s in st]),
        sandbox_connect_s=percentiles([s["connect"] for s in st]),
        trial_s=percentiles([r.seconds for r in records]),
        trials_per_minute_steady=steady,
        wall_s=round(wall, 1),
    )


async def report(run_name: str) -> None:
    """Attempts per trial action, and sandbox sessions per trial (a session is a child action of its trial)."""
    attempts = []
    sessions_by_parent = collections.Counter()
    phases = collections.Counter()
    async for a in flyte.remote.Action.listall.aio(for_run_name=run_name):
        phases[(a.task_name, a.phase.name)] += 1
        if (a.task_name or "").endswith(".trial"):
            attempts.append(len((await a.details.aio()).pb2.attempts))
        elif a.task_name == "firecracker":
            sessions_by_parent[a.pb2.metadata.parent or "?"] += 1
    print("actions:", dict(phases))
    print("trial attempts:", dict(collections.Counter(attempts)))
    print("sandbox sessions per trial:", dict(collections.Counter(sessions_by_parent.values())))


USAGE = """usage: python concurrency.py                run `concurrency` with its defaults
       python concurrency.py report <run>   attempts and sandbox sessions per trial, from a run"""


def main(argv: list[str]) -> int:
    if argv and not (argv[0] == "report" and len(argv) == 2):
        print(USAGE, file=sys.stderr)
        return 2
    flyte.init_from_config(root_dir=Path(__file__).parent)
    if argv:
        asyncio.run(report(argv[1]))
    else:
        print(flyte.with_runcontext(copy_style="all").run(concurrency).url)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
