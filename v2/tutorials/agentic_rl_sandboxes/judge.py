"""The LLM judge: scores a trial's memo against the task's rubric, without the sandbox.

After a trial, its verifier has already checked the memo's answer inside the sandbox. The judge reads the
memo and the tool log and decides, criterion by criterion, whether the work was done well (the right
source, the restatement noticed, the files cited). A trial's reward combines the two.

The judge is a cached task: judging the same trial with the same rubric again, in any run, costs nothing,
which is what makes rescoring a finished run with a new rubric cheap. Its API call is traced, so a retry
after the call returned replays the verdict instead of paying for it again.
"""

from __future__ import annotations

import random

import flyte
from pydantic import BaseModel

import worlds
from envs import JUDGE_MODEL, attempt_number, judge_env
from records import JudgeInput, JudgeResult, Rubric

# {{docs-fragment judge-trace}}
# The judge: a cached task whose one billed call is traced. Defined further down in judge.py: `ask_judge_model`
# (the API call) and `memo_has_answer`; `attempt_number` (which attempt this is) is in envs.py.

# The cache key is (trial, rubric) plus this salt: bump it when the judge prompt, model or schema changes.
# `rerun` only renames an aborted action (trial.survive_abort), so it is left out of the key.
JUDGE_CACHE_SALT = "judge-v3"


@flyte.trace
async def call_judge(inp: JudgeInput, rubric: Rubric) -> dict:
    """The billed call. Traced: a retry of `judge` replays the recorded verdict instead of paying again.

    Returns `{"criteria": [{"criterion", "met", "reason"}, ...], "n": number of criteria, "response_id"}`:
    one entry per criterion of the task's rubric and the rubric's own, in order."""
    return await ask_judge_model(inp, rubric)


@judge_env.task(cache=flyte.Cache(behavior="auto", salt=JUDGE_CACHE_SALT, ignored_inputs=("rerun",)), retries=2)
async def judge(inp: JudgeInput, rubric: Rubric = Rubric(), rerun: int = 0) -> JudgeResult:
    """Scores one trial: the verifier's reward and the judge's score, weighted by the rubric.

    `rerun` is 0 unless this action was aborted along with a failed trainer attempt (see trial.survive_abort).
    """
    if not memo_has_answer(inp.memo):
        # No memo, or no answer in it: nothing to judge, and no reward for quitting. No API call.
        return JudgeResult(task_id=inp.task_id, rubric=rubric.name, score=0.0, reward=0.0, criteria=[])
    verdict = await call_judge(inp, rubric)
    flake = float(flyte.get_custom_context().get("judge_flake_rate", "0"))
    if attempt_number() == 0 and random.Random(f"{inp.task_id}|{inp.memo}").random() < flake:
        # Fails after the judge call returned: the retry must replay it, not pay for it again.
        raise RuntimeError("failure injection: judge task failed after the judge call")
    met = sum(1 for c in verdict["criteria"][: verdict["n"]] if c.get("met"))
    score = met / max(1, verdict["n"])
    reward = rubric.verifier_weight * inp.verifier_reward + (1 - rubric.verifier_weight) * score
    return JudgeResult(
        task_id=inp.task_id,
        rubric=rubric.name,
        score=round(score, 4),
        reward=round(reward, 4),
        criteria=verdict["criteria"],
        response_id=verdict["response_id"],
    )


# {{/docs-fragment judge-trace}}


async def ask_judge_model(inp: JudgeInput, rubric: Rubric) -> dict:
    """One call to the judge model: every criterion of the task's rubric (plus the rubric's own), met or not.
    Returns {"criteria": [{"criterion", "met", "reason"}, ...], "n": number of criteria, "response_id"}."""
    import anthropic  # only the CPU image has it; the trainer imports this module but never calls the judge

    task = worlds.get_task(inp.task_id)
    criteria = task.rubric + rubric.extra_criteria
    prompt = JUDGE_PROMPT.format(
        question=task.question,
        answer=task.answer,
        criteria="\n".join(f"{i + 1}. {c}" for i, c in enumerate(criteria)),
        tool_log=inp.tool_log[-6000:] or "(none)",
        memo=inp.memo or "(no memo written)",
    )
    response = await anthropic.AsyncAnthropic().messages.parse(
        model=JUDGE_MODEL,
        max_tokens=4000,
        output_config={"effort": "low"},
        output_format=Verdict,
        messages=[{"role": "user", "content": prompt}],
    )
    print(f"JUDGE_CALL task={inp.task_id} rubric={rubric.name} id={response.id}", flush=True)
    criteria_met = [c.model_dump() for c in response.parsed_output.criteria] if response.parsed_output else []
    return {"criteria": criteria_met, "n": len(criteria), "response_id": response.id}


def memo_has_answer(memo: str) -> bool:
    """Whether the memo contains an `Answer: <value>` line with something after the colon."""
    return any(
        line.strip().lower().startswith("answer:") and line.split(":", 1)[1].strip() for line in memo.splitlines()
    )


class CriterionVerdict(BaseModel):
    criterion: str
    met: bool
    reason: str


class Verdict(BaseModel):
    criteria: list[CriterionVerdict]


JUDGE_PROMPT = """You grade an analyst's memo against a rubric. Each criterion is met or not met; judge only
from the memo and the tool log. The expected answer is given so you can check the figures. A criterion
about what the memo avoids (for example "makes no unsupported claims") is met only if the memo also gives
an answer; credit is for good work, not for saying little.

Question: {question}
Expected answer: {answer}

Rubric:
{criteria}

Tool calls the analyst made:
{tool_log}

The memo:
<memo>
{memo}
</memo>

For every criterion, in order, return whether it is met and a one-sentence reason."""
