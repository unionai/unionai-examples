"""The SkyRL generator that sends every trial to a durable Flyte action.

SkyRL's training loop asks its generator for a batch of trajectories each step. This generator turns the
batch into trials, one per (task, sample), and hands each one to `dispatch`, which runs it as a Flyte action
(a Harbor trial in a Union sandbox, then the judge). It is the seam SkyRL offers for custom environments;
where a generator would run each trial as a Ray task, this one runs it as a Flyte action.

Why a Flyte action: a finished action is kept. If the training task crashes mid-step and is retried, SkyRL
resumes from its checkpoint and asks for the same step again; the generator dispatches the same trials;
Flyte returns the ones that already finished instead of running them again.

That only works if a trial's identity (its inputs) is the same on the retry and different whenever the trial
should really run again. So every input is deterministic:

- `seed` is a hash of (run seed, step, task, sample);
- `policy_version` is a hash of the run's history: v0 from the base model and run seed, and each next
  version from the previous one plus the step's (trial, reward) pairs. It never resets on resume, and a fork
  with a different rubric (different rewards) gets different versions from step 2 on, while step 1's trials
  stay the same and are reused. Under the fully-async trainer it is a hash of the base model, the step and
  the rubric (see `weights_version`). An lr or LoRA rank other than the default enters too (`training_id`);
- the router's address is not an input: trials look it up (see analyst_agent.read_router_url).

This module has no Flyte or Ray imports, so the identity rules can be unit-tested on a laptop.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict
from typing import Awaitable, Callable, Optional, Protocol

from skyrl.train.generators.base import GeneratorInterface, TrajectoryID

from records import Rubric, TrialOutcome, TrialSpec, trial_seed

Dispatch = Callable[[TrialSpec], Awaitable[TrialOutcome]]


# {{docs-fragment generate}}
class LineageStore(Protocol):
    """Keeps the policy version of each step where a retried training task can read it back."""

    async def get(self, step: int) -> Optional[str]: ...

    async def put(self, step: int, version: str) -> None: ...


class UnionTrialGenerator(GeneratorInterface):
    """SkyRL's generator interface, `generate(batch) -> trajectories`, with every trial a Flyte action.

    `dispatch` runs one trial durably and returns its outcome (train.py: the trial, then the judge). An
    exception from `dispatch` means the trial's retries are spent: it comes back failed, its group is
    masked, and the step goes on.
    """

    def __init__(
        self,
        dispatch: Dispatch,
        lineage: LineageStore,
        base_model: str,
        run_seed: int,
        pad_token_id: int,
        on_trial_done: Optional[Callable[[int, int], None]] = None,
        pre_step: Optional[Callable[[int, str], Awaitable[None]]] = None,
        fully_async: bool = False,
        rubric: Optional[Rubric] = None,
        training: str = "",
    ):
        self.dispatch = dispatch  # runs one trial as a Flyte action (train.Trials.dispatch)
        self.lineage = lineage
        self.base_model = base_model
        self.run_seed = run_seed
        self.pad_token_id = pad_token_id
        self.on_trial_done = on_trial_done  # called after every trial (the mid-step crash injection uses it)
        self.pre_step = pre_step  # called before a step's trials (the held-out eval before training uses it)
        self.fully_async = fully_async  # SkyRL's fully-async trainer: see `weights_version`
        self.rubric = rubric  # part of every fully-async version: see `weights_version`
        self.training = training  # the training settings, as they enter a version: see `training_id`
        self.history: list[dict] = []
        # Finished trials per step, for `on_trial_done`. Per step, not per call: the fully-async trainer calls
        # `generate` once per prompt group, concurrently, and a step's count spans all of them.
        self.finished: dict[int, int] = defaultdict(int)

    async def generate(self, input_batch: dict, disable_tqdm: bool = False) -> dict:
        step = input_batch["batch_metadata"].global_step if input_batch.get("batch_metadata") else 1
        version = await self.version_for(step)  # the policy's identity: a hash of the run so far
        if self.pre_step is not None:
            await self.pre_step(step, version)  # e.g. the held-out eval, while the engines are awake
        started = time.monotonic()
        # One trial per (task, sample), each a Flyte action. On a retried step, finished ones come straight back.
        outcomes = await self.run_trials(self.specs_for(input_batch, step, version), step)
        await self.record_next_version(step, version, outcomes)
        masked, stats = mask_failed_groups(outcomes)
        # The step's metrics come from the outcomes as scored; SkyRL trains on the masked copies.
        self.record_step(step, version, time.monotonic() - started, stats, outcomes)
        return self.to_generator_output(masked, stats, outcomes)

    # {{/docs-fragment generate}}

    async def version_for(self, step: int) -> str:
        """The policy version a step's trials carry, read from the lineage; v0 for the run's first step. Under
        SkyRL's fully-async trainer, the trainer's weights version instead (see `weights_version`)."""
        if self.fully_async:
            return weights_version(self.base_model, self.run_seed, step, self.rubric, self.training)
        version = await self.lineage.get(step)
        if version is None:
            if step > 1 and await self.lineage.get(step - 1) is not None:
                raise RuntimeError(f"no policy version recorded for step {step}: step {step - 1} never finished")
            version = initial_version(self.base_model, self.run_seed)
            await self.lineage.put(step, version)
        return version

    async def record_next_version(self, step: int, version: str, outcomes: list[TrialOutcome]) -> None:
        """The policy after this step: a hash of this version and of these rewards as the trials returned them
        (before masking). Fully-async runs don't keep a reward lineage."""
        if not self.fully_async:
            await self.lineage.put(step + 1, next_version(version, outcomes, self.training))

    def specs_for(self, input_batch: dict, step: int, version: str) -> list[TrialSpec]:
        """One trial per (task, sample) in SkyRL's batch, every input deterministic."""
        specs = []
        for prompt, trajectory_id in zip(input_batch["prompts"], input_batch["trajectory_ids"]):
            # Our dataset's prompt is the task id (skyrl_exp.TaskDataset); SkyRL's trajectory id carries it too.
            task_id = prompt if isinstance(prompt, str) else trajectory_id.instance_id
            sample = trajectory_id.repetition_id
            specs.append(
                TrialSpec(
                    task_id=task_id,
                    sample_index=sample,
                    step=step,
                    policy_version=version,
                    seed=trial_seed(self.run_seed, step, task_id, sample),
                )
            )
        return specs

    async def run_trials(self, specs: list[TrialSpec], step: int) -> list[TrialOutcome]:
        """Dispatches every trial at once. A trial lost for good comes back failed instead of raising."""

        async def one(spec: TrialSpec) -> TrialOutcome:
            try:
                outcome = await self.dispatch(spec)
            except Exception as e:  # retries spent: mask, don't fail the step
                outcome = TrialOutcome(
                    trial_id=spec.trial_id,
                    task_id=spec.task_id,
                    sample_index=spec.sample_index,
                    failure=failure_kind(e),
                    stop_reason=f"error: {type(e).__name__}",
                )
            self.finished[step] += 1
            if self.on_trial_done:
                self.on_trial_done(step, self.finished[step])
            return outcome

        return list(await asyncio.gather(*(one(s) for s in specs)))

    def record_step(self, step: int, version: str, seconds: float, stats: dict, outcomes: list[TrialOutcome]):
        """The step's log. Rewards are averaged over the trials that finished, as they were scored (before
        masking); `stats` counts what was masked."""
        scored = [o for o in outcomes if not o.failure]
        self.history.append(
            {
                "step": step,
                "version": version,
                "seconds": round(seconds, 1),
                **stats,
                "mean_reward": mean([o.reward for o in scored]),
                "mean_verifier": mean([o.verifier_reward for o in scored]),
                "mean_judge": mean([o.judge_score for o in scored]),
            }
        )

    def to_generator_output(self, masked: list[TrialOutcome], stats: dict, outcomes: list[TrialOutcome]) -> dict:
        """The batch in SkyRL's `GeneratorOutput` shape: the masked copies, which SkyRL trains on. A trial with no
        tokens is one masked padding token. The metrics come from `outcomes`, the trials as they were scored."""
        prompts, responses, masks, logprobs = [], [], [], []
        for o in masked:
            if o.response_ids:
                prompts.append(o.prompt_ids)
                responses.append(o.response_ids)
                masks.append(o.loss_mask)
                logprobs.append(o.logprobs)
            else:
                prompts.append([self.pad_token_id])
                responses.append([self.pad_token_id])
                masks.append([0])
                logprobs.append([0.0])
        scored = [o for o in outcomes if not o.failure]
        metrics = {
            "generate/mean_reward": mean([o.reward for o in scored]),
            "generate/mean_verifier": mean([o.verifier_reward for o in scored]),
            "generate/mean_judge": mean([o.judge_score for o in scored]),
            "generate/avg_num_turns": mean([o.turns for o in scored]),
            "generate/num_failed_trajectories": stats["failed_trials"],
            "generate/num_masked_instances": stats["masked_groups"],
            "generate/num_masked_trajectories": stats["masked_trials"],
        }
        return {
            "prompt_token_ids": prompts,
            "response_ids": responses,
            "rewards": [o.reward for o in masked],
            "loss_masks": masks,
            "stop_reasons": [o.stop_reason for o in masked],
            "rollout_metrics": metrics,
            "rollout_logprobs": logprobs,
            "trajectory_ids": [TrajectoryID(instance_id=o.task_id, repetition_id=o.sample_index) for o in masked],
            "trajectory_generation_times": [o.seconds for o in masked],
            # The rest of SkyRL's GeneratorOutput: fields for features this example doesn't use.
            "trajectory_time_splits": None,
            "rollout_expert_indices": None,
            "rollout_sample_support": None,
            "is_last_step": None,
            "env_metrics": None,
            "pixel_values": None,
            "image_grid_thw": None,
        }


# {{docs-fragment mask}}
def mask_failed_groups(outcomes: list[TrialOutcome], timeout_threshold: int = 2) -> tuple[list[TrialOutcome], dict]:
    """The group-masking rule, applied after a trial's retries are spent. Returns masked copies of the
    outcomes, and counts; `outcomes` itself is not changed.

    A group is one task's samples in a step. Any trial that failed for a reason other than a timeout (an
    infrastructure failure after its retries, or an error) masks its whole group: dropping one sample would bias the group's baseline. Timeouts mask the group when there are
    `timeout_threshold` or more of them, and only the timed-out trials otherwise. A masked trial keeps no
    tokens to train on and no reward.
    """
    groups: dict[str, list[int]] = defaultdict(list)  # task id -> indexes of its trials in `outcomes`
    for i, o in enumerate(outcomes):
        groups[o.task_id].append(i)
    masked = list(outcomes)
    stats = {"masked_groups": 0, "masked_trials": 0, "failed_trials": 0, "timeouts": 0, "infra_failures": 0}
    for indexes in groups.values():
        errors = [i for i in indexes if outcomes[i].failure in ("infra", "error")]
        timeouts = [i for i in indexes if outcomes[i].failure == "timeout"]
        mask_group = bool(errors) or len(timeouts) >= timeout_threshold
        for i in indexes if mask_group else timeouts:
            n = len(outcomes[i].response_ids)
            masked[i] = outcomes[i].model_copy(update={"loss_mask": [0] * n, "logprobs": [0.0] * n, "reward": 0.0})
            stats["masked_trials"] += 1
        stats["failed_trials"] += len(errors) + len(timeouts)
        stats["timeouts"] += len(timeouts)
        stats["infra_failures"] += sum(1 for i in errors if outcomes[i].failure == "infra")
        stats["masked_groups"] += int(mask_group)
    return masked, stats


# {{/docs-fragment mask}}


# --- policy versions ---------------------------------------------------------------------------------------


def initial_version(base_model: str, run_seed: int) -> str:
    """v0: the base model, before any update."""
    return hashlib.sha256(f"v0|{base_model}|{run_seed}".encode()).hexdigest()[:16]


def next_version(prev: str, outcomes: list[TrialOutcome], training: str = "") -> str:
    """The policy after a step depends on the policy before it, on what it was trained on, and on how (the
    training settings, from `training_id`)."""
    pairs = sorted((o.trial_id, round(o.reward, 6), o.failure or "") for o in outcomes)
    return hashlib.sha256((prev + json.dumps(pairs) + training).encode()).hexdigest()[:16]


def weights_version(
    base_model: str, run_seed: int, step: int, rubric: Optional[Rubric] = None, training: str = ""
) -> str:
    """Under SkyRL's fully-async trainer, `generate` runs per prompt group, concurrently, while training goes
    on, so a trial's policy is the trainer's weights version at that step, not a lineage of rewards.

    The rubric is part of the version at every step. The weights after step 1 depend on the rewards, and so on
    the rubric, and a trial samples each turn from the live weights: a step-1 trial's later turns can come
    from an update. A fork with a new rubric runs all its trials again. The training settings enter the same
    way (see `training_id`)."""
    weights = f"{initial_version(base_model, run_seed)}|w{step}|{rubric_id(rubric or Rubric())}{training}"
    return hashlib.sha256(weights.encode()).hexdigest()[:16]


TRAINING_DEFAULTS = {"lr": 1e-6, "lora_rank": 0}  # `train`'s defaults (a test checks)


def training_id(lr: float = 1e-6, lora_rank: int = 0) -> str:
    """The training settings that shape the weights an update produces, as they enter a policy version: a
    recovery with another lr or LoRA rank must not get back trials sampled from the old run's updated weights.
    Only the settings that differ from the defaults enter, so at the defaults it's empty and every version a
    run with them recorded stays the same."""
    changed = {k: v for k, v in {"lr": lr, "lora_rank": lora_rank}.items() if v != TRAINING_DEFAULTS[k]}
    return f"|{json.dumps(changed, sort_keys=True)}" if changed else ""


def rubric_id(rubric: Rubric) -> str:
    """A rubric's identity: every field, so two rubrics that share a name but judge differently differ."""
    return hashlib.sha256(json.dumps(rubric.model_dump(), sort_keys=True).encode()).hexdigest()[:16]


class MemoryLineage:
    """A lineage store in memory, for tests."""

    def __init__(self):
        self.versions: dict[int, str] = {}

    async def get(self, step):
        return self.versions.get(step)

    async def put(self, step, version):
        self.versions[step] = version


def failure_kind(error: Exception) -> str:
    """How a trial lost for good is recorded: "infra" if its last attempt failed on the sandbox or the model
    server (an InfrastructureError, which reaches this process as a Flyte error whose code is that class
    name), "error" for anything else. Both mask the trial's group."""
    names = f"{type(error).__name__} {getattr(error, 'code', '')}"
    return "infra" if "InfrastructureError" in names else "error"


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
