"""The generator's output for SkyRL, and the group-masking rule applied after retries."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generator import MemoryLineage, UnionTrialGenerator, mask_failed_groups
from records import TrialOutcome
from test_replay_identity import batch


def outcome(task, n, failure=None, reward=1.0):
    return TrialOutcome(
        trial_id=f"s1-{task}-n{n}",
        task_id=task,
        sample_index=n,
        prompt_ids=[1, 2],
        response_ids=[3, 4, 5],
        loss_mask=[1, 0, 1],
        logprobs=[-0.1, 0.0, -0.2],
        stop_reason="submit" if not failure else "error",
        reward=reward,
        failure=failure,
    )


def test_mask_rule():
    outs = (
        [outcome("a", n) for n in range(4)]  # clean group
        + [outcome("b", 0, "error")]
        + [outcome("b", n) for n in range(1, 4)]  # one error: whole group
        + [outcome("c", 0, "timeout")]
        + [outcome("c", n) for n in range(1, 4)]  # one timeout: only it
        + [outcome("d", n, "timeout") for n in range(2)]
        + [outcome("d", n) for n in range(2, 4)]
    )  # two: group
    masked, _ = mask_failed_groups(outs)
    by_task = {t: [o for o in masked if o.task_id == t] for t in "abcd"}
    assert all(sum(o.loss_mask) == 2 for o in by_task["a"])
    assert all(sum(o.loss_mask) == 0 and o.reward == 0 for o in by_task["b"])
    assert sum(by_task["c"][0].loss_mask) == 0 and all(sum(o.loss_mask) == 2 for o in by_task["c"][1:])
    assert all(sum(o.loss_mask) == 0 for o in by_task["d"])


def test_mask_rule_counts():
    outs = (
        [outcome("b", 0, "error")]
        + [outcome("b", n) for n in range(1, 4)]
        + [outcome("c", 0, "timeout")]
        + [outcome("c", n) for n in range(1, 4)]
        + [outcome("d", n, "timeout") for n in range(2)]
        + [outcome("d", n) for n in range(2, 4)]
    )
    masked, stats = mask_failed_groups(outs)
    c = [o for o in masked if o.task_id == "c"]
    assert sum(c[0].loss_mask) == 0 and all(sum(o.loss_mask) == 2 for o in c[1:])
    assert stats == {"masked_groups": 2, "masked_trials": 9, "failed_trials": 4, "timeouts": 3, "infra_failures": 0}


def test_masking_returns_copies_and_leaves_the_outcomes_alone():
    outs = [outcome("b", 0, "error")] + [outcome("b", n) for n in range(1, 4)] + [outcome("a", n) for n in range(4)]
    before = [o.model_dump() for o in outs]
    masked, _ = mask_failed_groups(outs)
    assert [o.model_dump() for o in outs] == before  # the input, whose rewards the policy version hashes
    assert [o.reward for o in masked] == [0.0] * 4 + [1.0] * 4
    assert masked[4] is outs[4]  # unmasked trials are passed through as they are


def test_policy_version_hashes_rewards_before_masking():
    from generator import next_version

    seen = {}

    async def dispatch(spec):
        failure = "error" if spec.sample_index == 0 else None
        return outcome(spec.task_id, spec.sample_index, failure, reward=0.5)

    lineage = MemoryLineage()
    g = UnionTrialGenerator(dispatch, lineage, "m", run_seed=0, pad_token_id=0)
    original = g.run_trials

    async def keep(specs, step):
        seen["outcomes"] = await original(specs, step)
        return seen["outcomes"]

    g.run_trials = keep
    out = asyncio.run(g.generate(batch(["northwind-1"], 4, 1)))
    assert out["rewards"] == [0.0] * 4  # the group is masked in what SkyRL trains on
    v1 = lineage.versions[1]
    assert lineage.versions[2] == next_version(v1, seen["outcomes"])
    assert [o.reward for o in seen["outcomes"]] == [0.5] * 4  # ...but the version saw the unmasked rewards


def test_generator_output_shape_and_lost_trials():
    async def dispatch(spec):
        if spec.task_id == "marlow-2" and spec.sample_index == 0:
            raise RuntimeError("retries spent")
        return outcome(spec.task_id, spec.sample_index)

    g = UnionTrialGenerator(dispatch, MemoryLineage(), "m", run_seed=0, pad_token_id=0)
    out = asyncio.run(g.generate(batch(["northwind-1", "marlow-2"], 4, 1)))
    assert len(out["response_ids"]) == 8
    assert [t.instance_id for t in out["trajectory_ids"]] == ["northwind-1"] * 4 + ["marlow-2"] * 4
    lost_group = out["loss_masks"][4:]
    assert all(sum(m) == 0 for m in lost_group)
    assert out["rollout_metrics"]["generate/num_masked_instances"] == 1
    assert out["rewards"][4:] == [0.0] * 4


def test_fully_async_versions_follow_the_weights_not_the_rewards():
    seen = []

    async def dispatch(spec):
        seen.append(spec)
        return outcome(spec.task_id, spec.sample_index)

    lineage = MemoryLineage()
    g = UnionTrialGenerator(dispatch, lineage, "m", run_seed=0, pad_token_id=0, fully_async=True)
    # Under SkyRL's fully-async trainer, groups for the same weights version arrive one at a time.
    asyncio.run(g.generate(batch(["northwind-1"], 4, 3)))
    asyncio.run(g.generate(batch(["marlow-2"], 4, 3)))
    asyncio.run(g.generate(batch(["marlow-3"], 4, 4)))
    versions = {s.step: s.policy_version for s in seen}
    assert len({s.policy_version for s in seen if s.step == 3}) == 1
    assert versions[3] != versions[4]
    assert lineage.versions == {}  # no reward lineage: the trainer, not the generator, decides what was trained on


def test_a_trial_lost_to_infrastructure_is_classified_infra_and_masks_its_group():
    import flyte.errors

    from records import InfrastructureError

    async def dispatch(spec):
        if spec.sample_index == 0:
            # What the parent sees when the trial action's last retry raised InfrastructureError.
            raise flyte.errors.RuntimeUnknownError("InfrastructureError", "sandbox did not start")
        if spec.sample_index == 1:
            raise InfrastructureError("aborted 3 times")  # survive_abort gave up
        if spec.sample_index == 2:
            raise RuntimeError("a bug")
        return outcome(spec.task_id, spec.sample_index)

    g = UnionTrialGenerator(dispatch, MemoryLineage(), "m", run_seed=0, pad_token_id=0)
    outs = asyncio.run(g.run_trials(g.specs_for(batch(["northwind-1"], 4, 1), 1, "v"), 1))
    assert [o.failure for o in outs] == ["infra", "infra", "error", None]
    masked, stats = mask_failed_groups(outs)
    assert stats["masked_groups"] == 1 and stats["infra_failures"] == 2
    assert all(sum(o.loss_mask) == 0 and o.reward == 0 for o in masked)


def test_step_metrics_average_the_unmasked_rewards_of_trials_that_finished():
    async def dispatch(spec):
        if spec.task_id == "marlow-2" and spec.sample_index == 0:
            raise RuntimeError("retries spent")  # masks marlow-2's group
        reward = 1.0 if spec.task_id == "marlow-2" else 0.5
        return outcome(spec.task_id, spec.sample_index, reward=reward)

    g = UnionTrialGenerator(dispatch, MemoryLineage(), "m", run_seed=0, pad_token_id=0)
    out = asyncio.run(g.generate(batch(["northwind-1", "marlow-2"], 4, 1)))
    expected = round((4 * 0.5 + 3 * 1.0) / 7, 4)  # the 7 trials that finished, rewards as scored
    assert g.history[-1]["mean_reward"] == expected
    assert out["rollout_metrics"]["generate/mean_reward"] == expected
    assert g.history[-1]["masked_groups"] == 1
    assert out["rewards"] == [0.5] * 4 + [0.0] * 4  # what SkyRL trains on stays masked


def test_mid_step_count_accumulates_across_concurrent_prompt_groups():
    """The fully-async trainer calls `generate` once per prompt group, concurrently. The mid-step crash counts a
    step's finished trials across all of them, so `crash_after_trials=10` fires with 4 samples per group."""
    seen = []

    async def dispatch(spec):
        await asyncio.sleep(0)
        return outcome(spec.task_id, spec.sample_index)

    g = UnionTrialGenerator(
        dispatch,
        MemoryLineage(),
        "m",
        run_seed=0,
        pad_token_id=0,
        on_trial_done=lambda s, n: seen.append((s, n)),
        fully_async=True,
    )

    async def go():
        groups = ["northwind-1", "northwind-3", "marlow-2", "marlow-7"]
        await asyncio.gather(*(g.generate(batch([t], 4, 1)) for t in groups))
        await g.generate(batch(["northwind-1"], 4, 2))

    asyncio.run(go())
    assert sorted(n for s, n in seen if s == 1) == list(range(1, 17))
    assert sorted(n for s, n in seen if s == 2) == [1, 2, 3, 4]
