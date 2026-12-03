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
from records import RUBRIC_V2, EvalResult, Rubric
from test_train_hooks import task_loop  # noqa: F401  (a fixture)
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


def test_a_fully_async_rubric_fork_gets_its_own_versions_from_step_2():
    """Under the fully-async trainer a trial's version follows the step, not the rewards, so the rubric has to
    be in it: otherwise a fork's step-2 trials keep the source run's names and come back from it, trained
    under the old rubric. Step 1 runs on the base weights under any rubric, so its trials are still reused."""

    def versions(rubric: Rubric) -> list[str]:
        g = UnionTrialGenerator(
            None, MemoryLineage(), T.MODEL, run_seed=0, pad_token_id=0, fully_async=True, rubric=rubric
        )
        return [asyncio.run(g.version_for(step)) for step in (1, 2, 3)]

    v1, v2 = versions(Rubric()), versions(RUBRIC_V2)
    assert v1[0] == v2[0]
    assert v1[1] != v2[1] and v1[2] != v2[2]
    assert len(set(v1)) == 3


def test_a_fully_async_rubric_fork_gets_its_own_final_evaluation(task_loop):  # noqa: F811  (the fixture)
    """A fully-async run keeps no reward lineage, so the final evaluation's version must come from the same
    rubric-aware identity: otherwise a fork's final evaluation replays the source run's."""

    class MemoryStore:
        async def get(self, name):
            return None  # no lineage files: a fully-async run

        async def put(self, name, value):
            pass

    def final_version(rubric: Rubric) -> str:
        trials = T.Trials(task_loop, {}, rubric, scripted=True, context={})
        held_out = T.HeldOutEval(trials, MemoryStore(), run_seed=0, samples=1)
        seen = []

        async def on_vllm(weights, label, step, version, router_file):
            seen.append(version)
            return EvalResult(
                label=label,
                sampling={},
                max_turns=1,
                world="halcyon",
                step=step,
                trials=0,
                mean_reward=0,
                mean_verifier=0,
                per_task={},
            )

        held_out.on_vllm = on_vllm
        asyncio.run(held_out.after_training("/export", 2))
        return seen[0]

    assert final_version(Rubric()) != final_version(RUBRIC_V2)
    assert final_version(Rubric()) == final_version(Rubric())


def test_sync_versions_and_fully_async_step_1_are_unchanged():
    """Pinned: the versions runs before the rubric entered the fully-async hash used, so they still replay."""
    from generator import initial_version, weights_version

    assert initial_version(T.MODEL, 0) == "24390eb006730d46"
    assert weights_version(T.MODEL, 0, 1) == "94e58ea5ffd57463"
    assert weights_version(T.MODEL, 0, 1, RUBRIC_V2) == "94e58ea5ffd57463"


def test_the_judge_cache_ignores_rerun():
    """`rerun` renames an aborted judge action, but the verdict is the same: a judge that succeeded at rerun=1
    is a cache hit for `rescore`, which calls it with rerun=0."""
    from flyteidl2.core import interface_pb2

    from records import JudgeInput

    inp = JudgeInput(task_id="northwind-1", memo="Answer: 1", tool_log="", verifier_reward=1.0)

    async def key(rubric, rerun):
        task = judge_module.judge
        inputs = await convert.convert_from_native_to_inputs(task.native_interface, inp, rubric, rerun)
        h = convert.generate_inputs_hash_from_proto(inputs.proto_inputs)
        ignored = list(task.cache.get_ignored_inputs())
        return convert.generate_cache_key_hash(
            task.name, h, interface_pb2.TypedInterface(), "v", ignored, inputs.proto_inputs
        )

    assert asyncio.run(key(Rubric(), 0)) == asyncio.run(key(Rubric(), 1))
    assert asyncio.run(key(Rubric(), 0)) != asyncio.run(key(RUBRIC_V2, 0))
