"""A retried trainer must get back the trials it already ran, and a fork with a new rubric must not.

Flyte names a child action from (parent, task identity, inputs hash, call sequence), and recovery and
retries match finished actions by that name. These tests compute names with the SDK's own code
(`convert_from_native_to_inputs`, `generate_inputs_hash_from_proto`, `CallCounter`,
`ActionID.new_sub_action_from`) for the trial specs the generator produces.
"""

import asyncio
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flyte
from flyte._internal.runtime import convert
from flyte.models import ActionID, CallCounter

from generator import MemoryLineage, UnionTrialGenerator, initial_version, next_version
from records import TrialOutcome, TrialSpec

env = flyte.TaskEnvironment(name="identity-test")


@env.task
async def trial(spec: TrialSpec, world: str) -> str:  # same identity-relevant input as train.trial
    return spec.trial_id


TASK_IDENTITY = "train.trial"  # constant for one task definition; only inputs and order vary here


async def action_names(specs: list[TrialSpec], order: list[int]) -> dict[str, str]:
    """Names the controller would give these calls, made in `order`, from one attempt of the parent."""
    parent, counter, names = ActionID(name="a0", run_name="r1"), CallCounter(), {}
    for i in order:
        inputs = await convert.convert_from_native_to_inputs(trial.native_interface, specs[i], "world-a")
        h = convert.generate_inputs_hash_from_proto(inputs.proto_inputs)
        seq = counter.next(f"{TASK_IDENTITY}:{h}")
        names[specs[i].trial_id] = parent.new_sub_action_from(seq, TASK_IDENTITY, h, None).name
    return names


def batch(task_ids: list[str], samples: int, step: int):
    from skyrl.train.generators.base import BatchMetadata, TrajectoryID

    tids = [TrajectoryID(t, n) for t in task_ids for n in range(samples)]
    return {
        "prompts": [t.instance_id for t in tids],
        "trajectory_ids": tids,
        "env_classes": [None] * len(tids),
        "env_extras": None,
        "sampling_params": None,
        "batch_metadata": BatchMetadata(step, "train"),
    }


TASKS = ["northwind-1", "northwind-3", "marlow-2", "marlow-7"]


def test_dispatch_order_does_not_change_names():
    g = UnionTrialGenerator(None, MemoryLineage(), "Qwen/Qwen3-4B", run_seed=0, pad_token_id=0)
    specs = g.specs_for(batch(TASKS, 4, 2), step=2, version="v")
    forward = asyncio.run(action_names(specs, list(range(len(specs)))))
    shuffled = list(range(len(specs)))
    random.Random(7).shuffle(shuffled)
    assert asyncio.run(action_names(specs, shuffled)) == forward
    assert len(set(forward.values())) == len(specs)


def test_retry_reuses_specs_and_new_rubric_changes_later_steps():
    async def run_steps(rewards_step1: float, lineage=None):
        dispatched: dict[int, list[TrialSpec]] = {}

        async def dispatch(spec: TrialSpec) -> TrialOutcome:
            dispatched.setdefault(spec.step, []).append(spec)
            r = rewards_step1 if spec.step == 1 else 0.5
            return TrialOutcome(
                trial_id=spec.trial_id,
                task_id=spec.task_id,
                sample_index=spec.sample_index,
                prompt_ids=[1],
                response_ids=[2, 3],
                loss_mask=[1, 1],
                logprobs=[0.0, 0.0],
                stop_reason="submit",
                reward=r * (spec.sample_index % 2),
            )

        lineage = lineage or MemoryLineage()
        g = UnionTrialGenerator(dispatch, lineage, "Qwen/Qwen3-4B", run_seed=0, pad_token_id=0)
        for step in (1, 2):
            await g.generate(batch(TASKS, 4, step))
        return dispatched, lineage

    v1, lineage = asyncio.run(run_steps(1.0))

    # A retried trainer resumes at step 2 with the same lineage: same specs, so same action names.
    async def resume():
        seen = []

        async def dispatch(spec):
            seen.append(spec)
            return TrialOutcome(trial_id=spec.trial_id, task_id=spec.task_id, sample_index=spec.sample_index)

        g = UnionTrialGenerator(dispatch, lineage, "Qwen/Qwen3-4B", run_seed=0, pad_token_id=0)
        await g.generate(batch(TASKS, 4, 2))
        return seen

    assert sorted(resume_specs := asyncio.run(resume()), key=lambda s: s.trial_id) == sorted(
        v1[2], key=lambda s: s.trial_id
    )
    assert len(resume_specs) == 16

    # A fork whose rubric changed step 1's rewards: step 1 trials are the same, step 2's are new.
    v2, _ = asyncio.run(run_steps(0.25))
    assert v2[1] == v1[1]
    assert {s.policy_version for s in v2[2]} != {s.policy_version for s in v1[2]}
    names_v1 = asyncio.run(action_names(v1[2], list(range(16))))
    names_v2 = asyncio.run(action_names(v2[2], list(range(16))))
    assert not set(names_v1.values()) & set(names_v2.values())


def test_versions_never_reset():
    v0 = initial_version("m", 0)
    outs = [TrialOutcome(trial_id="s1-a-n0", task_id="a", sample_index=0, reward=1.0)]
    assert next_version(v0, outs) != v0
    assert next_version(v0, outs) == next_version(v0, list(reversed(outs)))
    assert initial_version("m", 1) != v0
