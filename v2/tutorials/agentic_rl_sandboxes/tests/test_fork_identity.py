"""A fork with a new rubric reuses step 1's trials only if their action names don't change.

A child's name comes from its parent's name, its task, its inputs and its call sequence. `train` is the root
of its run (always `a0`) and `trial` doesn't take the rubric, so step 1's trial names are the same under any
rubric. Had `train` been a child that took the rubric, every trial under it would have been renamed.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flyte._internal.runtime import convert
from flyte.models import ActionID, CallCounter

import judge as judge_module
import train as T
import trial as trial_module
from generator import MemoryLineage, UnionTrialGenerator
from records import RUBRIC_V2, Rubric
from test_replay_identity import TASK_IDENTITY, batch, trial

TASKS = ["northwind-1", "northwind-3", "marlow-2", "marlow-7"]


async def name_of(parent: ActionID, task, identity: str, *args, **kwargs) -> str:
    inputs = await convert.convert_from_native_to_inputs(task.native_interface, *args, **kwargs)
    h = convert.generate_inputs_hash_from_proto(inputs.proto_inputs)
    return parent.new_sub_action_from(CallCounter().next(f"{identity}:{h}"), identity, h, None).name


async def step1_trial_names(parent: ActionID) -> list[str]:
    g = UnionTrialGenerator(None, MemoryLineage(), T.MODEL, run_seed=0, pad_token_id=0)
    specs = g.specs_for(batch(TASKS, 4, 1), step=1, version=await g.version_for(1))
    return [await name_of(parent, trial, TASK_IDENTITY, s, "world-a") for s in specs]


def test_trials_do_not_take_the_rubric():
    assert "rubric" not in trial_module.trial.native_interface.inputs
    assert "rubric" in T.train.native_interface.inputs and "rubric" in judge_module.judge.native_interface.inputs


def test_a_rubric_fork_of_the_root_keeps_step_one_trial_names():
    root = ActionID(name="a0", run_name="r1")  # the root of the source run and of its fork alike
    assert asyncio.run(step1_trial_names(root)) == asyncio.run(step1_trial_names(root))


def test_under_a_parent_that_takes_the_rubric_every_trial_is_renamed():
    pipeline = ActionID(name="a0", run_name="r1")

    def train_name(rubric: Rubric) -> str:
        return asyncio.run(name_of(pipeline, T.train, "train.train", steps=20, rubric=rubric))

    v1, v2 = train_name(Rubric()), train_name(RUBRIC_V2)
    assert v1 != v2
    names_v1 = asyncio.run(step1_trial_names(ActionID(name=v1, run_name="r1")))
    names_v2 = asyncio.run(step1_trial_names(ActionID(name=v2, run_name="r1")))
    assert not set(names_v1) & set(names_v2)


def test_a_fully_async_run_is_not_forked_with_a_new_rubric(monkeypatch):
    """A fully-async trial's policy version is a hash of the base model and the step, which doesn't see the
    rubric: a fork's step-2 trials and final evaluation would keep the source run's names and come back from
    it. So `fork_with_rubric` refuses a fully-async source run."""
    import ops

    reruns = []
    monkeypatch.setattr(ops.flyte, "rerun", lambda *a, **k: reruns.append((a, k)))
    monkeypatch.setattr(ops, "run_inputs", lambda run_name: {"fully_async": True, "steps": 2})
    try:
        ops.fork_with_rubric("async-run")
    except ValueError as e:
        assert "fully_async" in str(e)
    else:
        raise AssertionError("forked a fully-async run")
    assert reruns == []

    monkeypatch.setattr(ops, "run_inputs", lambda run_name: {"fully_async": False, "steps": 20})
    ops.fork_with_rubric("sync-run")
    assert reruns == [(("sync-run",), {"recover": True, "rubric": RUBRIC_V2})]
