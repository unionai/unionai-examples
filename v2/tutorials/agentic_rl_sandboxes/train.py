# /// script
# requires-python = "==3.12"
# dependencies = [
#    "flyte==2.15.1",
#    "flyteplugins-union==0.26.2",
#    "flyteplugins-ray==2.15.1",
#    "harbor==0.27.0",
#    "mcp==2.3.0",
#    "transformers==5.16.1",
#    "anthropic==2.15.0",
#    "httpx==0.29.0",
# ]
# main = "train"
# params = ""
# ///
"""Train an analyst agent with SkyRL, one Union sandbox per trial, every trial a durable Flyte action.

    train                     SkyRL on one GPU node (a reusable Ray environment), the root of the run
      ├─ build_world ×3       cached: each world's disk, built once (trial.py)
      ├─ per step, per (task, sample):
      │    trial              a Harbor trial in a sandbox forked from the world disk (trial.py)
      │    judge              the LLM judge, cached on (trial, rubric), its call traced (judge.py)
      └─ the held-out world, before training (SkyRL's engines) and after it (the final checkpoint)

    flyte run --copy-style all train.py train --steps 20

SkyRL's training loop is unchanged. What this file adds is the generator's `dispatch`: every trial SkyRL
asks for becomes a Flyte action, so a crashed or retried trainer gets its finished trials back.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import functools
import json
import logging
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import flyte
import flyte.errors
import flyte.io
import flyte.report
import flyte.storage
import httpx

import worlds
from envs import EVAL_WORLD, MODEL, TRAIN_WORLDS, attempt_number, trainer_env
from records import (
    SAMPLING,
    EvalResult,
    FailureInjection,
    Rubric,
    StepLog,
    TrainSummary,
    TrialOutcome,
    TrialSpec,
    trial_seed,
)
from trial import build_all_worlds, trial_and_judge, world_of


# {{docs-fragment train}}
# Retries: two for the injected crashes of a failures run, one for whatever else goes wrong.
@trainer_env.task(retries=3, report=True)
async def train(
    steps: int = 20,
    run_seed: int = 0,
    model: str = MODEL,
    max_turns: int = 12,
    thinking: bool = True,
    max_tokens_per_turn: int = 2048,
    rubric: Rubric = Rubric(),
    scripted: bool = False,
    lora_rank: int = 0,
    lr: float = 1e-6,
    eval_samples: int = 4,
    check_eval_parity: bool = False,
    fully_async: bool = False,
    failures: FailureInjection = FailureInjection(),
) -> TrainSummary:
    """SkyRL's training loop, unchanged, with a generator that runs every trial as a Flyte action.

    Run it as the root of a run. A root action is always named `a0`, and a child's name comes from its
    parent's name and its own inputs. Trials don't take the rubric, so a fork of this run with a new rubric
    gives step 1's trials the same names and reuses them; a parent above `train` that took the rubric would
    rename them all.
    """
    # SkyRL and Ray are only in the trainer's image; the CPU images load this module too.
    import ray

    from generator import training_id
    from skyrl_exp import UnionExp, make_config

    store = RunStore(flyte.ctx().run_base_dir)  # small JSON files in the run's storage: the router's address
    context = {"router_ref": store.path("router.json"), **failures.context()}
    task_ids = [t.task_id for w in TRAIN_WORLDS for t in worlds.tasks(w)]
    training = dict(steps=steps, run_seed=run_seed, lora_rank=lora_rank, lr=lr, fully_async=fully_async)
    cfg = make_config(model, n_tasks=len(task_ids), run_name=flyte.ctx().action.run_name, **training)
    settings = training_id(lr=lr, lora_rank=lora_rank)  # part of the policy versions after an update

    # {{docs-fragment train-flow}}
    # The worlds (built once, cached), and the dispatcher that runs each trial SkyRL asks for as a Flyte action.
    agent = AgentSettings(model, max_turns, thinking, max_tokens_per_turn)
    trials = Trials(asyncio.get_running_loop(), await build_all_worlds(), rubric, scripted, context, agent, settings)
    held_out = HeldOutEval(trials, store, run_seed, eval_samples)  # "before training" runs as the generator's pre_step
    crashes = InjectedCrashes(failures, flyte.ctx().action.run_name)  # none, unless asked for

    # SkyRL's loop, unchanged, with our generator: SkyRL calls make_generator(cfg, tokenizer, client) itself.
    make_generator = functools.partial(new_generator, trials, store, held_out, crashes, run_seed, fully_async)
    started = time.monotonic()
    start_ray(cfg)
    try:
        experiment = UnionExp(cfg, task_ids, make_generator, crashes.before_checkpoint)
        await asyncio.to_thread(experiment.run)  # SkyRL's loop is synchronous and runs its own event loop
    finally:
        ray.shutdown()  # a retry on this replica starts from a clean Ray driver
    print(f"TRAIN_DONE attempt={attempt_number()} seconds={time.monotonic() - started:.0f}", flush=True)

    # The final checkpoint, served by vLLM on this node and scored on the held-out world.
    export_dir = final_export(cfg.trainer.export_path, updates=steps)  # the weights after every update, checked
    if eval_samples:
        await held_out.after_training(export_dir, steps)
    # {{/docs-fragment train-flow}}

    if check_eval_parity and eval_samples:
        await held_out.parity_check()  # the base weights on vLLM: comparable with "before training"
    history = experiment.generator.history if experiment.generator else []
    summary = train_summary(history, await held_out.all_results(), (await flyte.io.Dir.from_local(export_dir)).path)
    await write_report(summary)
    return summary


# {{/docs-fragment train}}


@dataclasses.dataclass(frozen=True)
class AgentSettings:
    """The policy's base model and how the agent runs a trial. The held-out evals use the same settings."""

    model: str = MODEL
    max_turns: int = 12
    thinking: bool = True  # Qwen3's thinking mode: a <think> block before each reply
    max_tokens_per_turn: int = 2048  # room for the thinking


# {{docs-fragment train-dispatch}}
class Trials:
    """Runs trials as Flyte actions, for SkyRL's generator.

    SkyRL's loop runs in a worker thread with its own event loop. Flyte actions are launched from the task's
    event loop, where the Flyte controller lives. `dispatch`, which the generator calls, hands each trial
    over to the task's loop and waits for its outcome.
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        worlds_by_id: dict,
        rubric: Rubric,
        scripted: bool,
        context: dict[str, str],
        agent: Optional[AgentSettings] = None,
        training: str = "",
    ):
        self.loop = loop  # the `train` task's event loop
        self.worlds_by_id = worlds_by_id  # world id ("northwind") -> its disk, from build_world
        self.rubric = rubric
        self.scripted = scripted
        # What trials read without it being part of their identity: the router's address (a file every trainer
        # attempt rewrites) and the failure-injection rates.
        self.context = context
        self.agent = agent or AgentSettings()  # the base model and how the agent runs: the same for every trial
        self.training = training  # lr and LoRA rank, as they enter policy versions (generator.training_id)

    async def dispatch(self, spec: TrialSpec) -> TrialOutcome:
        """Called by the generator, on SkyRL's loop."""
        return await on_task_loop(self.run(spec), self.loop)

    async def run(self, spec: TrialSpec, context: Optional[dict] = None) -> TrialOutcome:
        """On the task's loop: the trial, then the judge, each its own Flyte action (trial.trial_and_judge)."""
        a = self.agent
        with flyte.custom_context(**(context or self.context)):
            world = self.worlds_by_id[world_of(spec.task_id)]
            return await trial_and_judge(
                spec, world, self.rubric, self.scripted, a.model, a.max_turns,
                thinking=a.thinking, max_tokens_per_turn=a.max_tokens_per_turn,
            )  # fmt: skip


async def on_task_loop(coro, loop: asyncio.AbstractEventLoop):
    """Runs `coro` on `loop` (the task's) and waits for it from the current loop (SkyRL's, another thread)."""
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))


# {{/docs-fragment train-dispatch}}


# {{docs-fragment new-generator}}
def new_generator(
    trials: Trials,
    store: RunStore,
    held_out: HeldOutEval,
    crashes: InjectedCrashes,
    run_seed: int,
    fully_async: bool,
    cfg,
    tokenizer,
    inference_client,
):
    """The generator SkyRL asks for on every trainer attempt, once its inference engines are up. `train` binds
    the first six arguments; SkyRL passes the last three.

    It publishes this attempt's router address first (`router.json` in the run's storage): trials look the
    address up rather than taking it as an input, so a retried trainer's trials keep their names. Every trial
    the generator asks for goes to `trials.dispatch`, which runs it as a Flyte action.
    """
    from generator import UnionTrialGenerator  # imports SkyRL: trainer image only

    router = {"url": reachable_url(inference_client.proxy_url)}
    # SkyRL calls this from its own thread; storage calls run on the task's loop. Wait until it's written.
    asyncio.run_coroutine_threadsafe(store.put("router.json", router), trials.loop).result()
    return UnionTrialGenerator(
        trials.dispatch,
        StoreLineage(store, trials.loop),
        base_model=trials.agent.model,
        run_seed=run_seed,
        pad_token_id=tokenizer.pad_token_id or 0,
        on_trial_done=crashes.mid_step,
        pre_step=held_out.before_training,
        fully_async=fully_async,
        rubric=trials.rubric,
        training=trials.training,
    )


# {{/docs-fragment new-generator}}


def start_ray(cfg) -> None:
    """Connects this process to the node's Ray cluster the way SkyRL expects: SkyRL's `initialize_ray`, with
    three changes for running inside a Flyte task.

    - Flyte's Ray plugin has already connected this process, so that connection is closed first: SkyRL's
      `ray.init` would fail as a second one.
    - The plugin ships the task's working directory to Ray, and that directory collects what this task
      downloads (the model, caches), past Ray's 512 MiB limit. `.rayignore` keeps it to the code's own files
      for later attempts. SkyRL's workers run SkyRL's code, installed in the image: they need no files.
    - Flyte sets LOG_LEVEL to a number ("30"), and SkyRL hands LOG_LEVEL to loguru, which only takes names, in
      this process and in every worker. So the name goes in this process's environment and the workers'.
    """
    import ray  # trainer image only
    from skyrl.backends.skyrl_train.utils.ppo_utils import sync_registries
    from skyrl.train.utils.utils import prepare_runtime_environment

    Path(".rayignore").write_text(RAYIGNORE)
    if ray.is_initialized():
        ray.shutdown()
    level = os.environ.get("LOG_LEVEL", "INFO")
    os.environ["LOG_LEVEL"] = logging.getLevelName(int(level)) if level.isdigit() else level.upper()

    # From here on, what SkyRL's `initialize_ray` does, with LOG_LEVEL added to the workers' environment.
    os.environ["RAY_BACKEND_LOG_LEVEL"] = "fatal"
    env_vars = {**prepare_runtime_environment(cfg), "LOG_LEVEL": os.environ["LOG_LEVEL"]}
    log_dir = Path(cfg.trainer.log_path).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    env_vars["SKYRL_LOG_FILE"] = os.environ["SKYRL_LOG_FILE"] = str(
        log_dir / f"infra-{time.strftime('%y%m%d_%H%M%S')}.log"
    )
    # Flyte runs this task as a Ray job whose runtime env already sets LOG_LEVEL (to "30"): let ours win.
    os.environ["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
    ray.init(runtime_env={"env_vars": env_vars}, log_to_driver=True)
    sync_registries()


RAYIGNORE = """# Written by train.start_ray. Ray ships this directory to its workers: only the code, not downloads.
*
!*.py
"""


# --- failure injection ------------------------------------------------------------------------------------


# {{docs-fragment crash-injection}}
# On the node's disk: a retry on the same reusable replica sees what an earlier attempt left there.
INJECTION_MARKERS = Path("/tmp/analyst-rl/injected")


class InjectedCrashes:
    """The trainer crashes `FailureInjection` asks for. Each fires the first time the run reaches its point and
    never again in that run, so the retry that resumes from the checkpoint goes past it."""

    def __init__(self, failures: FailureInjection, run_name: str, markers: Path = INJECTION_MARKERS):
        self.failures = failures
        self.markers = markers / run_name

    def mid_step(self, step: int, trials_done: int) -> None:
        """The trainer dies mid-step, once `crash_after_trials` of step `crash_at_step`'s trials have finished.
        The generator calls this after every trial."""
        f = self.failures
        if step == f.crash_at_step and trials_done == f.crash_after_trials and self.fire_once("mid-step"):
            print(f"INJECTED_DRIVER_CRASH step={step} trials_done={trials_done} mode={f.crash_mode}", flush=True)
            if f.crash_mode == "exit":  # the process dies, as on an out-of-memory kill or a lost node
                os._exit(1)
            raise flyte.errors.RuntimeSystemError("InjectedDriverCrash", f"driver crash at step {step}")

    def before_checkpoint(self, step: int) -> None:
        """The trainer dies after step `crash_before_checkpoint_at`'s update, before its checkpoint is written.
        SkyRL calls this before every checkpoint."""
        print(f"CHECKPOINT_SAVE step={step} attempt={attempt_number()}", flush=True)
        if step == self.failures.crash_before_checkpoint_at and self.fire_once("before-checkpoint"):
            print(f"INJECTED_CRASH_BEFORE_CHECKPOINT step={step}", flush=True)
            raise flyte.errors.RuntimeSystemError("InjectedCrash", f"crash after step {step}'s update")

    def fire_once(self, point: str) -> bool:
        marker = self.markers / point
        if marker.exists():
            return False
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        return True


# {{/docs-fragment crash-injection}}


# --- the held-out evaluation -------------------------------------------------------------------------------


class HeldOutEval:
    """The held-out world, scored with the same trials (tasks, samples, seeds) before and after training.

    Before training it runs on SkyRL's own engines, just before step 1's trials. After training it runs on
    the final checkpoint, served by vLLM on this node once Ray has released the GPUs. `results` keeps every
    score in the order it ran.
    """

    def __init__(
        self, trials: Trials, store: RunStore, run_seed: int, samples: int, max_in_flight: Optional[int] = None
    ):
        self.trials = trials
        self.store = store
        self.run_seed = run_seed
        self.samples = samples
        self.max_in_flight = max_in_flight  # at most this many trials at once (None: all of them)
        self.results: list[EvalResult] = []
        self.before: Optional[concurrent.futures.Future] = None  # the before-training eval, once started

    async def run(self, label: str, step: int, version: str, router_ref: str) -> EvalResult:
        """On the task's loop: every held-out trial against the policy at `router_ref`, no failures injected."""
        context = {"router_ref": router_ref, "kill_sandbox_rate": "0", "judge_flake_rate": "0"}
        specs = eval_specs(version, self.run_seed, self.samples)
        slots = asyncio.Semaphore(self.max_in_flight or len(specs))

        async def one(spec: TrialSpec) -> TrialOutcome:
            async with slots:
                return await self.trials.run(spec, context)

        outcomes = await asyncio.gather(*(one(s) for s in specs), return_exceptions=True)
        result = summarize_eval(label, step, outcomes, self.trials.agent.max_turns)
        self.results.append(result)
        await self.remember(result)
        return result

    async def remember(self, result: EvalResult) -> None:
        """Keeps the result in the run's storage, so a retried `train` still reports evaluations an earlier
        attempt ran (the one before training runs only on the attempt that runs step 1)."""
        if self.store is None:
            return
        stored = (await self.store.get(EVALS_FILE)) or {"results": []}
        kept = [r for r in stored["results"] if r["label"] != result.label]
        await self.store.put(EVALS_FILE, {"results": kept + [result.model_dump()]})

    async def all_results(self) -> list[EvalResult]:
        """Every evaluation of this run, whichever attempt ran it, in the order they ran."""
        stored = (await self.store.get(EVALS_FILE)) if self.store is not None else None
        return [EvalResult(**r) for r in stored["results"]] if stored else list(self.results)

    async def before_training(self, step: int, version: str) -> None:
        """The generator's `pre_step` hook, on SkyRL's loop: the base model, on the engines about to generate
        step 1. It runs once, and every step-1 caller waits for it: under the fully-async trainer each prompt
        group asks, and one that went ahead could get the weights updated while the eval is still sampling."""
        if not (self.samples and step == 1):
            return
        if self.before is None:  # every caller is on SkyRL's loop: no other caller runs between check and set
            before = self.run("before training", step, version, self.trials.context["router_ref"])
            self.before = asyncio.run_coroutine_threadsafe(before, self.trials.loop)
            result = await asyncio.wrap_future(self.before)
            print(f"EVAL step={step} {result.model_dump()}", flush=True)
        else:
            await asyncio.wrap_future(self.before)

    async def parity_check(self) -> EvalResult:
        """The "after" path (a standalone vLLM) on the base weights, once training is done and Ray has released
        the GPUs. It should match "before training" (SkyRL's engines, the same weights) within noise: that is
        what makes the before and after scores comparable."""
        model = self.trials.agent.model
        return await self.on_vllm(model, "parity: base weights via vLLM", 0, "parity-base", "router-parity.json")

    async def after_training(self, export_dir: str, final_step: int) -> EvalResult:
        """The final checkpoint, served by vLLM. Its version is the policy the last update produced: from the
        reward lineage, or under the fully-async trainer (no lineage) the weights version, which sees the rubric,
        so a rubric fork's final evaluation runs again rather than coming back from the source run."""
        from generator import weights_version  # imports SkyRL: trainer image only

        produced = await self.store.get(lineage_file(final_step + 1))  # the policy the last update produced
        model, rubric, training = self.trials.agent.model, self.trials.rubric, self.trials.training
        after = final_step + 1
        version = produced["version"] if produced else weights_version(model, self.run_seed, after, rubric, training)
        result = await self.on_vllm(export_dir, "after training", final_step, f"final-{version}", "router-final.json")
        result.checkpoint_step = final_step
        await self.remember(result)
        print(f"EVAL final checkpoint_step={final_step} {result.model_dump()}", flush=True)
        return result

    async def on_vllm(self, weights: str, label: str, step: int, version: str, router_file: str) -> EvalResult:
        """Serves `weights` with vLLM, publishes its address under `router_file`, and runs the eval on it."""
        async with serve_weights(weights, self.trials.agent.model) as url:
            await self.store.put(router_file, {"url": url})
            return await self.run(label, step, version, self.store.path(router_file))


def eval_specs(version: str, run_seed: int, samples: int) -> list[TrialSpec]:
    """The held-out trials. Before and after training use exactly these: the same tasks, samples and seeds
    (independent of the step); only the policy version, and so the action names, differ."""
    return [
        TrialSpec(
            task_id=t.task_id,
            sample_index=n,
            step=0,
            policy_version=f"eval-{version}",
            seed=trial_seed(run_seed, 0, t.task_id, n),
        )
        for t in worlds.tasks(EVAL_WORLD)
        for n in range(samples)
    ]


def summarize_eval(label: str, step: int, outcomes: list, max_turns: int) -> EvalResult:
    """Mean reward and verifier pass rate over the trials that finished (lost ones are left out)."""
    finished = [o for o in outcomes if isinstance(o, TrialOutcome) and not o.failure]
    per_task: dict[str, list[float]] = {}
    for o in finished:
        per_task.setdefault(o.task_id, []).append(o.reward)
    return EvalResult(
        label=label,
        sampling=SAMPLING,
        max_turns=max_turns,
        world=EVAL_WORLD,
        step=step,
        trials=len(finished),
        mean_reward=round(sum(o.reward for o in finished) / max(1, len(finished)), 4),
        mean_verifier=round(sum(o.verifier_reward for o in finished) / max(1, len(finished)), 4),
        per_task={k: round(sum(v) / len(v), 3) for k, v in per_task.items()},
    )


def final_export(export_path: str, updates: int) -> str:
    """The exported policy that holds `updates` policy updates: the latest of SkyRL's Hugging Face exports
    (`<export_path>/global_step_<n>/policy`) whose update count, written next to it by
    `skyrl_exp.track_updates`, is `updates`. Raises if there is none: weights with a different number of
    updates are never served as the final checkpoint."""
    from skyrl_exp import read_updates  # imports SkyRL: trainer image only

    exports = sorted(Path(export_path).glob("global_step_*"), key=lambda p: int(p.name.rsplit("_", 1)[1]))
    counts = {e.name: read_updates(str(e)) for e in exports}
    matching = [e for e in exports if counts[e.name] == updates]
    if not matching:
        raise RuntimeError(f"no export under {export_path} holds {updates} updates: {counts or 'no exports'}")
    policy = matching[-1] / "policy"
    return str(policy if policy.exists() else matching[-1])


@contextlib.asynccontextmanager
async def serve_weights(weights: str, base_model: str, port: int = 8100):
    """Serves weights with vLLM on this node (a LoRA export as an adapter on the base model) and yields the
    URL trial pods reach it at. `--generation-config vllm`: no sampling defaults from the model, since every
    request carries its own (`records.SAMPLING`)."""
    if (Path(weights) / "adapter_config.json").exists():
        cmd = ["vllm", "serve", base_model, "--enable-lora", "--lora-modules", f"policy={weights}"]
    else:
        cmd = ["vllm", "serve", weights, "--served-model-name", "policy"]
    cmd += ["--host", "0.0.0.0", "--port", str(port), "--max-model-len", "16384"]
    cmd += ["--gpu-memory-utilization", "0.85", "--generation-config", "vllm"]
    server = subprocess.Popen(cmd)
    try:
        async with httpx.AsyncClient() as client:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited while starting: {cmd}")
                try:
                    if (await client.get(f"http://127.0.0.1:{port}/health")).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(2)
            else:
                raise RuntimeError(f"vLLM did not become healthy on port {port} in 20 minutes: {cmd}")
        yield f"http://{socket.gethostbyname(socket.gethostname())}:{port}"
    finally:
        server.terminate()
        server.wait(timeout=60)


# --- state a retried trainer and its trials find in the run's storage --------------------------------------


class RunStore:
    """Small JSON files under the run's storage: the router's address (rewritten by every trainer attempt)
    and the policy version of each step (the generator's lineage)."""

    def __init__(self, root: str):
        self.root = root

    def path(self, name: str) -> str:
        return flyte.storage.join(self.root, name)

    async def put(self, name: str, value: dict) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(value, f)
        try:
            await flyte.storage.put(f.name, self.path(name))
        finally:
            os.unlink(f.name)

    async def get(self, name: str) -> Optional[dict]:
        if not await flyte.storage.exists(self.path(name)):
            return None
        return json.loads(b"".join([c async for c in flyte.storage.get_stream(self.path(name))]))


class StoreLineage:
    """The generator's lineage store (see generator.LineageStore). The generator runs on SkyRL's loop;
    storage calls run on the task's loop, like everything else that talks to Flyte."""

    def __init__(self, store: RunStore, loop: asyncio.AbstractEventLoop):
        self.store = store
        self.loop = loop

    async def get(self, step: int) -> Optional[str]:
        value = await on_task_loop(self.store.get(lineage_file(step)), self.loop)
        return value["version"] if value else None

    async def put(self, step: int, version: str) -> None:
        await on_task_loop(self.store.put(lineage_file(step), {"version": version}), self.loop)


EVALS_FILE = "evals.json"  # the run's held-out evaluations, in the run's storage


def lineage_file(step: int) -> str:
    """Where the run's storage keeps the policy version of a step."""
    return f"lineage/{step}.json"


def reachable_url(url: str) -> str:
    """The router's URL as other pods reach it: a localhost address becomes this pod's IP."""
    return url.replace("127.0.0.1", socket.gethostbyname(socket.gethostname()))


# --- the run's result --------------------------------------------------------------------------------------


def train_summary(history: list[dict], evals: list[EvalResult], model: str) -> TrainSummary:
    """The per-step log (from the generator), the held-out scores, and where the trained weights are."""
    attempt = attempt_number()
    steps = [
        StepLog(
            step=h["step"],
            policy_version=h["version"],
            mean_reward=h["mean_reward"],
            mean_verifier=h["mean_verifier"],
            mean_judge=h["mean_judge"],
            masked_groups=h["masked_groups"],
            failed_trials=h["failed_trials"],
            seconds=h["seconds"],
            attempt=attempt,
        )
        for h in history
    ]
    return TrainSummary(steps=steps, evals=evals, model=model, attempts=attempt + 1)


async def write_report(summary: TrainSummary) -> None:
    """The run's report tab: the held-out scores and the per-step table."""
    rows = "".join(
        f"<tr><td>{s.step}</td><td>{s.mean_reward:.3f}</td><td>{s.masked_groups}</td>"
        f"<td>{s.failed_trials}</td><td>{s.seconds:.0f}</td></tr>"
        for s in summary.steps
    )
    evals = "".join(
        f"<p>Held-out {e.world}, {e.label}: mean reward {e.mean_reward:.3f} "
        f"(verifier {e.mean_verifier:.3f}, {e.trials} trials)</p>"
        for e in summary.evals
    )
    flyte.report.get_tab("training").log(
        f"{evals}<table><tr><th>step</th><th>mean reward</th><th>masked groups</th><th>failed trials</th>"
        f"<th>seconds</th></tr>{rows}</table><p>trainer attempts: {summary.attempts}</p>"
    )
    await flyte.report.flush.aio()


if __name__ == "__main__":
    flyte.init_from_config(root_dir=Path(__file__).parent)
    # The whole folder goes in the code bundle: trial pods import harbor_union and analyst_agent, which this
    # module doesn't import at load time.
    print(flyte.with_runcontext(copy_style="all").run(train).url)
