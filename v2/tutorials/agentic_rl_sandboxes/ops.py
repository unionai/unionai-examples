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
# main = "smoke"
# params = ""
# ///
"""The operations around training.

smoke              the trial tier end to end with a scripted policy: worlds, sandboxes, tools,
                   verifier, judge. Run it before spending GPU time.
rescore            a finished run's trials, judged again with a new rubric. No trial runs again.
fork_with_rubric   a finished `train` run, retrained with a new rubric: step 1's trials are reused.
evaluate           the held-out world with more samples than `train` takes: the base model against a
                   checkpoint, both served by vLLM on one GPU.

flyte run --copy-style all ops.py smoke
flyte run --copy-style all ops.py rescore --run_name <run>
python ops.py fork <run>
"""

from __future__ import annotations

import asyncio
import math
import statistics
import sys
from pathlib import Path

import flyte
import flyte.io
import flyte.remote
from pydantic import BaseModel

import worlds
from envs import MODEL, TRAIN_WORLDS, cpu_driver_env, eval_env
from judge import judge
from records import RUBRIC_V2, EvalResult, JudgeInput, Rubric, TrialOutcome, TrialSpec
from train import AgentSettings, HeldOutEval, RunStore, Trials
from trial import build_all_worlds, finished_trials, trial_and_judge, world_of


class SmokeResult(BaseModel):
    trials: int
    lost: int
    mean_verifier_even: float
    mean_verifier_odd: float
    judge_scores: dict[str, float]


@cpu_driver_env.task
async def smoke(
    n_tasks: int = 4,
    samples: int = 4,
    kill_sandbox_rate: float = 0.0,
    judge_flake_rate: float = 0.0,
    rubric: Rubric = Rubric(),
    use_judge: bool = True,
) -> SmokeResult:
    """Everything but the GPU, with a scripted policy: even samples write the task's reference memo
    (reward 1), odd samples give up (reward 0)."""
    worlds_by_id = await build_all_worlds()
    tasks = [t for w in TRAIN_WORLDS for t in worlds.tasks(w)][:n_tasks]
    specs = [
        TrialSpec(task_id=t.task_id, sample_index=n, step=0, policy_version="smoke", seed=1000 * i + n)
        for i, t in enumerate(tasks)
        for n in range(samples)
    ]
    with flyte.custom_context(kill_sandbox_rate=str(kill_sandbox_rate), judge_flake_rate=str(judge_flake_rate)):
        results = await asyncio.gather(
            *(
                trial_and_judge(s, worlds_by_id[world_of(s.task_id)], rubric, scripted=True, use_judge=use_judge)
                for s in specs
            ),
            return_exceptions=True,
        )
    for spec, result in zip(specs, results):
        if isinstance(result, BaseException):
            print(f"TRIAL_LOST {spec.trial_id}: {type(result).__name__}: {result}", flush=True)
    outcomes = [o for o in results if isinstance(o, TrialOutcome)]
    even = [o.verifier_reward for o in outcomes if o.sample_index % 2 == 0]
    odd = [o.verifier_reward for o in outcomes if o.sample_index % 2 == 1]
    return SmokeResult(
        trials=len(outcomes),
        lost=len(specs) - len(outcomes),
        mean_verifier_even=sum(even) / max(1, len(even)),
        mean_verifier_odd=sum(odd) / max(1, len(odd)),
        judge_scores={o.trial_id: o.judge_score for o in outcomes},
    )


# {{docs-fragment rescore}}
# A new rubric for a finished run: `judge` (judge.py) again on every trial the run finished, none run again.
class RescoreResult(BaseModel):
    source_run: str
    rubric: str
    trials: int
    judged: int
    mean_reward_by_step: dict[int, float]


@cpu_driver_env.task
async def rescore(run_name: str, rubric: Rubric = RUBRIC_V2) -> RescoreResult:
    """Re-judges every trial of a finished run with a new rubric. No trial runs again: their outputs are
    read back from the run's actions. `judge` is cached on (trial, rubric), so rescoring with a rubric a
    run already used costs no API calls at all."""
    records = await finished_trials(run_name)  # trial.py: every finished trial's record, from the run's actions
    judged = [r for r in records if r.failure is None]
    verdicts = await asyncio.gather(*(judge(JudgeInput.from_record(r), rubric) for r in judged))
    by_step: dict[int, list[float]] = {}
    for record, verdict in zip(judged, verdicts):
        by_step.setdefault(record.step, []).append(verdict.reward)
    return RescoreResult(
        source_run=run_name,
        rubric=rubric.name,
        trials=len(records),
        judged=len(verdicts),
        mean_reward_by_step={k: round(sum(v) / len(v), 4) for k, v in sorted(by_step.items())},
    )


# {{/docs-fragment rescore}}


class EvalComparison(BaseModel):
    base: EvalResult
    checkpoint: EvalResult
    per_task_difference: dict[str, float]  # checkpoint minus base, task by task
    mean_difference: float
    ci95: tuple[float, float]  # of the mean difference, paired over tasks (Student's t)


@eval_env.task
async def evaluate(
    checkpoint: flyte.io.Dir, checkpoint_step: int, samples: int = 16, model: str = MODEL, rubric: Rubric = Rubric()
) -> EvalComparison:
    """The held-out world on the base model and on a checkpoint (an export of `train`), both served by vLLM on
    this node: the same trials (tasks, samples, seeds), sampling and agent settings as `train`'s evaluations,
    with `samples` per task instead of `train`'s 4."""
    weights = await checkpoint.download()
    agent = AgentSettings(model=model)
    trials = Trials(asyncio.get_running_loop(), await build_all_worlds(), rubric, False, {}, agent)
    held_out = HeldOutEval(trials, RunStore(flyte.ctx().run_base_dir), 0, samples, max_in_flight=24)
    base = await held_out.on_vllm(model, "base model (vLLM)", 0, "base", "router-base.json")
    label = f"checkpoint step {checkpoint_step} (vLLM)"
    tuned = await held_out.on_vllm(weights, label, checkpoint_step, f"ckpt-{checkpoint_step}", "router-checkpoint.json")
    tuned.checkpoint_step = checkpoint_step
    return compare(base, tuned)


# Two-sided 95% critical values of Student's t, by degrees of freedom (the held-out world has 8 tasks: 7).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def compare(base: EvalResult, tuned: EvalResult) -> EvalComparison:
    """The checkpoint's per-task mean reward minus the base model's, and a 95% interval for their mean."""
    tasks = sorted(set(base.per_task) & set(tuned.per_task))
    differences = {t: round(tuned.per_task[t] - base.per_task[t], 3) for t in tasks}
    d = list(differences.values())
    mean = statistics.mean(d)
    half = T95.get(len(d) - 1, 1.96) * statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return EvalComparison(
        base=base,
        checkpoint=tuned,
        per_task_difference=differences,
        mean_difference=round(mean, 4),
        ci95=(round(mean - half, 4), round(mean + half, 4)),
    )


def fork_with_rubric(run_name: str, rubric: Rubric = RUBRIC_V2):
    """Retrains from a finished `train` run with a new rubric. Step 1's trials are reused (same names);
    judging re-runs, and later steps regenerate, since the new rewards change the policy after step 1.

    A `fully_async` run is refused: its trials' policy versions follow the step, not the rewards
    (generator.weights_version), so a fork's later trials and final evaluation would keep the source run's
    names and come back from it, trained under the old rubric."""
    if run_inputs(run_name).get("fully_async"):
        raise ValueError(f"{run_name} trained with fully_async: a rubric fork would replay its trials, not retrain")
    return flyte.rerun(run_name, recover=True, rubric=rubric)


def run_inputs(run_name: str) -> dict:
    """The inputs a run's root task was called with."""
    return dict(flyte.remote.Run.get(run_name).inputs())


USAGE = """usage: python ops.py               run `smoke`
       python ops.py fork <run>    retrain a finished `train` run with the v2 rubric"""


def main(argv: list[str]) -> int:
    if argv and not (argv[0] == "fork" and len(argv) == 2):
        print(USAGE, file=sys.stderr)
        return 2
    flyte.init_from_config(root_dir=Path(__file__).parent)
    if argv:
        try:
            print(fork_with_rubric(argv[1]).url)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
    else:
        print(flyte.with_runcontext(copy_style="all").run(smoke).url)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
