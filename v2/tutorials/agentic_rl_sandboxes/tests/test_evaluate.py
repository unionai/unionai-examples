"""`ops.evaluate`: the base model against a checkpoint on the held-out world, and how the two compare."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ops
import train as T
from records import EvalResult, TrialOutcome


def result(per_task: dict[str, float]) -> EvalResult:
    return EvalResult(
        label="x", world="halcyon", step=0, mean_reward=0.0, mean_verifier=0.0, per_task=per_task, trials=1
    )


def test_compare_gives_the_paired_difference_and_its_interval():
    base = result({f"halcyon-{i}": 0.2 for i in range(1, 9)})
    tuned = result({f"halcyon-{i}": 0.2 + d for i, d in enumerate([0.1, 0.3, 0.0, 0.2, 0.1, 0.4, -0.1, 0.2], 1)})
    c = ops.compare(base, tuned)
    assert c.mean_difference == pytest.approx(0.15)
    # sd of the differences is 0.1604; t(7) = 2.365; half width = 2.365 * 0.1604 / sqrt(8) = 0.134
    assert c.ci95 == pytest.approx((0.0159, 0.2841), abs=1e-3)
    assert c.per_task_difference["halcyon-7"] == pytest.approx(-0.1)


def test_held_out_eval_keeps_at_most_max_in_flight_trials_running():
    running, peak = 0, 0

    class SlowTrials:
        agent = T.AgentSettings(max_turns=12)
        context = {"router_ref": "x"}
        loop = None

        async def run(self, spec, context=None):
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            return TrialOutcome(trial_id=spec.trial_id, task_id=spec.task_id, sample_index=spec.sample_index)

    held_out = T.HeldOutEval(SlowTrials(), store=None, run_seed=0, samples=16, max_in_flight=24)
    result = asyncio.run(held_out.run("x", 0, "v", "router"))
    assert result.trials == 8 * 16 and peak == 24


def test_evaluate_takes_a_checkpoint_and_a_sample_count():
    inputs = ops.evaluate.native_interface.inputs
    assert {"checkpoint", "checkpoint_step", "samples", "model", "rubric"} <= set(inputs)


def test_a_checkpoint_evaluation_is_named_by_the_checkpoint_not_only_its_step():
    """Trials don't take the served weights as an input, so the version must name them: otherwise a recovered
    `evaluate` of another checkpoint from the same step replays the first one's trials."""
    import ops

    a = ops.checkpoint_version("s3://bucket/run-a/export/global_step_20/policy", 20)
    b = ops.checkpoint_version("s3://bucket/run-b/export/global_step_20/policy", 20)
    assert a != b and a.startswith("ckpt-20-")
    assert a == ops.checkpoint_version("s3://bucket/run-a/export/global_step_20/policy", 20)
