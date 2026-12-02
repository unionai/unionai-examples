"""One trial: one attempt by the policy at one task, in its own sandbox.

    build_world      once per world: a sandbox installs the tools and writes the files, then its disk is
                     committed. Every trial starts from a copy-on-write fork of that disk.
    trial            a Flyte task: a Harbor trial whose environment is a Union sandbox on a fork of the
                     world disk, and whose agent runs in this pod. Retried when the sandbox fails.
    trial_and_judge  the trial, then the judge: what the trainer, the evals and the smoke test call.

A trial's inputs are its identity, so a retried trainer gets finished trials back instead of running them
again. Anything that must not change that identity (the router's address, failure-injection rates) comes
through `flyte.custom_context`, which is not part of an action's identity.
"""

from __future__ import annotations

import asyncio
import json
import random
import tempfile
import time
from pathlib import Path

import flyte
import flyte.errors
import flyte.remote
from flyteplugins.union import sandbox
from flyteplugins.union.sandbox import SandboxVolume

import worlds
from envs import MODEL, RECIPE, RUNTIME, WORLD_PACKAGES, attempt_number, trial_env, world_env
from judge import judge
from records import (
    InfrastructureError,
    JudgeInput,
    Rubric,
    TrialOutcome,
    TrialRecord,
    TrialSpec,
    split_prompt_response,
)

HERE = Path(__file__).parent


# {{docs-fragment build-world}}
# A world's disk, built once. WORLD_PACKAGES (envs.py) are the pinned file-format libraries the tools need;
# HERE is this file's folder, which holds the two files the build uploads.
@world_env.task(cache="auto", retries=1)
async def build_world(world_id: str, recipe: str = RECIPE, runtime: str = RUNTIME) -> SandboxVolume:
    """Builds a world's disk: tools installed, files generated, every task checked. Cached, so it runs
    once per (world, recipe, runtime), across all runs. `recipe` isn't read here: it is part of the cache
    key, so bumping it builds a new disk.

    The build sandbox reaches PyPI and nothing else. It runs this script, never model output.
    """
    builder = sandbox.SandboxEnvironment(
        name="world-builder",
        resources=flyte.Resources(cpu=2, memory="4Gi"),
        network=sandbox.Network.pypi(),
        runtime_class=runtime,
        max_duration=1800,
    )
    async with builder.session(f"build-{world_id}") as session:
        try:
            await session.run(["pip", "install", "--break-system-packages", *WORLD_PACKAGES], timeout=900)
            for f in ("worlds.py", "tools_server.py"):
                await session.fs.upload(str(HERE / f), f"{worlds.TOOLS_DIR}/{f}")
            await session.run(["python3", f"{worlds.TOOLS_DIR}/worlds.py", "files", world_id, worlds.WORLD_ROOT])
            await check_world(session, world_id)  # every task's reference memo passes its verifier
            await session.run(["rm", "-rf", worlds.OUTPUT_DIR])  # trials start with no memo
            return await session.commit()
        except BaseException:
            await session.cancel("world build failed")  # nothing half-built is kept
            raise


# {{/docs-fragment build-world}}


# {{docs-fragment trial-decorator}}
@trial_env.task(retries=2, timeout=flyte.Timeout(max_runtime=1500))
async def trial(
    spec: TrialSpec,
    world: SandboxVolume,
    scripted: bool = False,
    model: str = MODEL,
    max_turns: int = 12,
    thinking: bool = True,
    max_tokens_per_turn: int = 2048,
) -> TrialRecord:
    """One attempt at one task: a Harbor trial in a sandbox forked from the task's world disk."""
    # Harbor is only in the CPU image; the trainer imports this module to call `trial`, never to run it.
    from harbor.trial.trial import Trial

    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        # Our agent (AnalystAgent, in this pod) on our environment (UnionSandboxEnvironment, a sandbox).
        agent = {
            "model_path": model,
            "max_turns": max_turns,
            "thinking": thinking,
            "max_tokens_per_turn": max_tokens_per_turn,
        }
        config = harbor_trial_config(spec, world, scripted, agent, Path(tmp))
        result = await (await Trial.create(config)).run()
    # Harbor doesn't raise what goes wrong in a trial: it records the exception's class name and message.
    failure = result.exception_info
    # InfrastructureError and Sandbox*: the sandbox failed. ConnectionError: the router stayed unreachable.
    if failure and any(k in failure.exception_type for k in ("InfrastructureError", "Sandbox", "ConnectionError")):
        # The sandbox or the model server failed, not the agent: Flyte retries the trial.
        raise InfrastructureError(f"{failure.exception_type}: {failure.exception_message[:500]}")
    return trial_record(spec, result, time.monotonic() - started)


# {{/docs-fragment trial-decorator}}


# {{docs-fragment trial-and-judge}}
async def trial_and_judge(
    spec: TrialSpec,
    world: SandboxVolume,
    rubric: Rubric,
    scripted: bool,
    model: str = MODEL,
    max_turns: int = 12,
    use_judge: bool = True,
    thinking: bool = True,
    max_tokens_per_turn: int = 2048,
) -> TrialOutcome:
    """Runs a trial, then judges it: the outcome a trainer step, an eval or a smoke test needs.

    Not a task: it runs in the caller's process (`train`, `smoke`, ...) and launches `trial` and `judge`,
    each its own Flyte action in its own pod.
    """
    agent = (model, max_turns, thinking, max_tokens_per_turn)
    record = await survive_abort(lambda rerun: trial(spec.model_copy(update={"rerun": rerun}), world, scripted, *agent))
    verdict = None
    if record.failure is None and use_judge:  # a trial that failed is masked, not judged
        judge_input = JudgeInput.from_record(record)
        verdict = await survive_abort(lambda rerun: judge(judge_input, rubric, rerun))
    return TrialOutcome.from_record(record, verdict)


# {{/docs-fragment trial-and-judge}}


# {{docs-fragment survive-abort}}
async def survive_abort(call, max_reruns: int = 3):
    """Runs `call(rerun)` and, if its action was aborted, runs it again with `rerun + 1`, up to `max_reruns`
    times after the first call: enough for `train`'s 3 retries, each of which may abort the child once.

    When an attempt of a parent task fails by raising, Flyte aborts the children it still had in flight, and an
    aborted action can't run again under its name. `rerun` is one of the child's inputs, so raising it gives
    the child a new name and a fresh start. Children that had finished keep `rerun` 0 and come back as they were.
    """
    for rerun in range(max_reruns + 1):
        try:
            return await call(rerun)
        except flyte.errors.ActionAbortedError:
            print(f"RERUN_AFTER_ABORT rerun={rerun + 1}", flush=True)
    raise InfrastructureError(f"aborted {max_reruns + 1} times")


# {{/docs-fragment survive-abort}}


async def build_all_worlds() -> dict[str, SandboxVolume]:
    """Every world's disk, by world id. Cached: after the first run, this returns at once."""
    disks = await asyncio.gather(*(build_world(w) for w in worlds.WORLD_IDS))
    return dict(zip(worlds.WORLD_IDS, disks))


async def finished_trials(run_name: str) -> list[TrialRecord]:
    """Every trial a run finished, read back from its actions. No trial runs again."""
    records = []
    # `.aio` is the async form of a Flyte remote call. "o0" is Flyte's name for a task's single output.
    async for action in flyte.remote.Action.listall.aio(for_run_name=run_name, in_phase=("succeeded",)):
        if (action.task_name or "").endswith(".trial"):
            details = await action.details.aio()
            records.append((await details.typed_outputs.aio({"o0": TrialRecord}))["o0"])
    return records


def harbor_trial_config(spec: TrialSpec, world: SandboxVolume, scripted: bool, agent: dict, root: Path):
    """The Harbor trial: our agent (it runs in this pod) and our environment (a sandbox on the world disk).

    Harbor builds both from import paths and JSON kwargs, so three things are handed over indirectly:
    - the environment, `harbor_union:UnionSandboxEnvironment`, gets the world disk by name (`register_world`);
    - the agent, `analyst_agent:AnalystAgent`, gets the router's address as `router_ref`, a file in the run's
      storage it reads on every connection, taken from `flyte.custom_context`;
    - the failure-injection rate comes from `flyte.custom_context` too, so it never changes a trial's identity.
    """
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig

    import harbor_union  # imports Harbor: like `trial`, only ever runs in the CPU image

    context = flyte.get_custom_context()
    task = worlds.get_task(spec.task_id)
    kill_rate = float(context.get("kill_sandbox_rate", "0"))
    kill = attempt_number() == 0 and random.Random(spec.seed).random() < kill_rate
    agent_kwargs = {
        **agent,  # the model, the turn limit, thinking mode, tokens per turn
        "router_ref": context.get("router_ref", ""),
        "seed": spec.seed,
        "scripted": scripted,
        # The scripted policy writes the reference memo on even samples and gives up on odd ones.
        "scripted_memo": task.solution if spec.sample_index % 2 == 0 else None,
        "kill_sandbox_at_turn": 2 if kill else -1,
    }
    environment_kwargs = {
        "world": harbor_union.register_world(f"world-{task.world_id}", world),
        "runtime_class": RUNTIME,
        "session_name": f"sbx-{spec.trial_id}",
    }
    return TrialConfig(
        task=TaskConfig(path=worlds.write_task_dir(task, root / "tasks")),
        trial_name=spec.trial_id,
        trials_dir=root / "trials",
        agent=AgentConfig(import_path="analyst_agent:AnalystAgent", kwargs=agent_kwargs),
        environment=EnvironmentConfig(import_path="harbor_union:UnionSandboxEnvironment", kwargs=environment_kwargs),
    )


def trial_record(spec: TrialSpec, result, seconds: float) -> TrialRecord:
    """The trial's tokens, memo and verifier verdict, from Harbor's result."""
    failure = result.exception_info
    meta = (result.agent_result.metadata if result.agent_result else None) or {}
    record = TrialRecord(
        trial_id=spec.trial_id,
        task_id=spec.task_id,
        sample_index=spec.sample_index,
        step=spec.step,
        seconds=round(seconds, 1),
    )
    if failure or not meta.get("tito_tokens"):
        record.failure = "timeout" if failure and "Timeout" in failure.exception_type else "error"
        record.stop_reason = failure.exception_type if failure else "no trajectory"
        return record
    prompt, response, loss_mask, logprobs = split_prompt_response(
        meta["tito_tokens"], meta["tito_loss_mask"], meta["tito_logprobs"]
    )
    rewards = (result.verifier_result.rewards or {}) if result.verifier_result else {}
    record.prompt_ids = prompt
    record.response_ids = response
    record.loss_mask = loss_mask
    record.logprobs = logprobs
    record.stop_reason = meta["stop_reason"]
    record.turns = meta["turns"]
    record.verifier_reward = float(rewards.get("reward", 0.0))
    record.memo = meta.get("memo", "")
    record.tool_log = meta.get("tool_log", "")
    record.tool_calls = meta.get("tool_calls", [])
    record.sandbox_startup = meta.get("sandbox_startup", {})
    record.sandbox_start_s = float(record.sandbox_startup.get("total", 0.0))
    return record


async def check_world(session, world_id: str) -> None:
    """Fails the build unless the tools read the files and every task's reference memo passes the verifier."""
    out = await session.run(["python3", worlds.TOOLS_SERVER, "call", "read_pdf", '{"path": "reports/Q3-report.pdf"}'])
    facts = worlds.facts(world_id)
    if f"{facts.revenue_m[worlds.REGIONS[0]]:.1f}" not in out.stdout:
        raise RuntimeError(f"read_pdf does not show the report's figures:\n{out.stdout[:2000]}")
    with tempfile.TemporaryDirectory() as tmp:
        for t in worlds.tasks(world_id):
            task_dir = worlds.write_task_dir(t, Path(tmp))
            await session.fs.upload_dir(str(task_dir), f"/tmp/check/{t.task_id}")
            await session.fs.write_text("/tmp/check/memo.md", t.solution)
            check = await session.run(
                [
                    "python3",
                    f"/tmp/check/{t.task_id}/tests/check.py",
                    f"/tmp/check/{t.task_id}/tests/expected.json",
                    "/tmp/check/memo.md",
                ]
            )
            if json.loads(check.stdout)["reward"] != 1.0:
                raise RuntimeError(f"{t.task_id}: the reference memo fails the verifier: {check.stdout}")
    await session.run(["rm", "-rf", "/tmp/check"])  # the committed disk keeps no trace of the check


def world_of(task_id: str) -> str:
    """`northwind-3` -> `northwind`."""
    return task_id.rsplit("-", 1)[0]
