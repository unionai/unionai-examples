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


def test_a_fully_async_rubric_fork_gets_its_own_versions_at_every_step():
    """Under the fully-async trainer a trial's version follows the step, not the rewards, so the rubric has to
    be in it: otherwise a fork's trials keep the source run's names and come back from it. Step 1 included: a
    step-1 trial samples each turn from the live weights, so its later turns can come from an update trained
    under the old rubric."""

    def versions(rubric: Rubric) -> list[str]:
        g = UnionTrialGenerator(
            None, MemoryLineage(), T.MODEL, run_seed=0, pad_token_id=0, fully_async=True, rubric=rubric
        )
        return [asyncio.run(g.version_for(step)) for step in (1, 2, 3)]

    v1, v2 = versions(Rubric()), versions(RUBRIC_V2)
    assert all(a != b for a, b in zip(v1, v2))
    assert len(set(v1)) == 3 and v1 == versions(Rubric())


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


def test_sync_versions_are_unchanged():
    """Pinned: the versions synchronous runs used, so they still replay. Fully-async versions changed when the
    rubric entered them at every step."""
    from generator import initial_version

    assert initial_version(T.MODEL, 0) == "24390eb006730d46"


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


# --- the training settings: a recovery with another lr or LoRA rank must not replay trials after an update ---

def outcomes():
    from records import TrialOutcome

    return [
        TrialOutcome(trial_id="t1", task_id="northwind-1", sample_index=0, reward=0.5),
        TrialOutcome(trial_id="t2", task_id="northwind-1", sample_index=1, reward=0.0, failure="infra"),
    ]


def test_at_the_default_lr_and_lora_rank_every_version_is_unchanged():
    """Pinned: the versions from before the training settings entered them. At the defaults the settings add
    nothing, so every finished run still replays."""
    from generator import initial_version, next_version, training_id, weights_version

    assert training_id() == "" and training_id(lr=1e-6, lora_rank=0) == ""
    v0 = initial_version(T.MODEL, 0)
    assert next_version(v0, outcomes(), training_id()) == "e4a811970b1b8be2"
    assert [weights_version(T.MODEL, 0, s, Rubric(), training_id()) for s in (1, 2)] == [
        "8619159f84a68e73",
        "16b32622e7b0888d",
    ]


def test_the_defaults_are_trains_defaults():
    import inspect

    from generator import TRAINING_DEFAULTS

    params = inspect.signature(T.train.func).parameters
    assert {k: params[k].default for k in TRAINING_DEFAULTS} == TRAINING_DEFAULTS


def test_another_lr_or_lora_rank_changes_the_versions_after_an_update():
    """Synchronous: step 1 runs on the base weights under any settings; the policy after it depends on them."""
    from generator import initial_version, next_version, training_id

    v0 = initial_version(T.MODEL, 0)
    default = next_version(v0, outcomes(), training_id())
    for changed in (training_id(lr=2e-6), training_id(lora_rank=32)):
        assert changed and next_version(v0, outcomes(), changed) != default
    assert training_id(lr=2e-6) != training_id(lora_rank=32)


def test_a_sync_generator_carries_the_training_settings_into_its_lineage():
    from generator import training_id

    def step_2_version(training: str) -> str:
        g = UnionTrialGenerator(None, MemoryLineage(), T.MODEL, run_seed=0, pad_token_id=0, training=training)
        asyncio.run(g.version_for(1))
        asyncio.run(g.record_next_version(1, asyncio.run(g.version_for(1)), outcomes()))
        return asyncio.run(g.version_for(1)), asyncio.run(g.version_for(2))

    (s1_default, s2_default), (s1_lr, s2_lr) = step_2_version(training_id()), step_2_version(training_id(lr=2e-6))
    assert s1_default == s1_lr and s2_default != s2_lr


def test_fully_async_versions_and_the_final_evaluation_carry_the_training_settings(task_loop):  # noqa: F811
    """Fully-async: every step, as with the rubric, since a trial samples from the live weights."""
    from generator import training_id

    def versions(training: str) -> list[str]:
        g = UnionTrialGenerator(
            None, MemoryLineage(), T.MODEL, run_seed=0, pad_token_id=0, fully_async=True, training=training
        )
        return [asyncio.run(g.version_for(step)) for step in (1, 2)]

    assert all(a != b for a, b in zip(versions(training_id()), versions(training_id(lora_rank=32))))

    class MemoryStore:
        async def get(self, name):
            return None

        async def put(self, name, value):
            pass

    def final_version(training: str) -> str:
        trials = T.Trials(task_loop, {}, Rubric(), scripted=True, context={}, training=training)
        held_out = T.HeldOutEval(trials, MemoryStore(), run_seed=0, samples=1)
        seen = []

        async def on_vllm(weights, label, step, version, router_file):
            seen.append(version)
            return EvalResult(label=label, sampling={}, max_turns=1, world="halcyon", step=step, trials=0,
                              mean_reward=0, mean_verifier=0, per_task={})

        held_out.on_vllm = on_vllm
        asyncio.run(held_out.after_training("/export", 2))
        return seen[0]

    assert final_version(training_id()) != final_version(training_id(lr=2e-6))
