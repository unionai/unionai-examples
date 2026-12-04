"""The records passed between tasks: what a trial's outcome carries over from its record and its verdict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from records import JudgeInput, JudgeResult, TrialOutcome, TrialRecord

RECORD = TrialRecord(
    trial_id="s3-northwind-2-n1", task_id="northwind-2", sample_index=1, step=3, prompt_ids=[1, 2],
    response_ids=[3, 4, 5], loss_mask=[1, 0, 1], logprobs=[-0.1, 0.0, -0.3], stop_reason="submit",
    verifier_reward=1.0, memo="Margin 41.2%.\n\nAnswer: 41.2\n", tool_log="read_pdf(...)", tool_calls=[{"turn": 0}],
    turns=4, seconds=31.5, sandbox_start_s=2.1, sandbox_startup={"total": 2.1},
)  # fmt: skip


def copied_field_by_field(record: TrialRecord) -> TrialOutcome:
    """How `trial_and_judge` built an outcome before `from_record`."""
    return TrialOutcome(
        trial_id=record.trial_id, task_id=record.task_id, sample_index=record.sample_index,
        prompt_ids=record.prompt_ids, response_ids=record.response_ids, loss_mask=record.loss_mask,
        logprobs=record.logprobs, stop_reason=record.stop_reason, verifier_reward=record.verifier_reward,
        failure=record.failure, turns=record.turns, seconds=record.seconds,
    )  # fmt: skip


def test_an_unjudged_outcome_is_the_record_with_no_reward():
    assert TrialOutcome.from_record(RECORD) == copied_field_by_field(RECORD)
    failed = RECORD.model_copy(update={"failure": "timeout"})
    assert TrialOutcome.from_record(failed) == copied_field_by_field(failed)


def test_a_judged_outcome_carries_the_verdict():
    verdict = JudgeResult(task_id="northwind-2", rubric="v1", score=0.75, reward=0.875)
    expected = copied_field_by_field(RECORD)
    expected.judge_score, expected.reward = 0.75, 0.875
    assert TrialOutcome.from_record(RECORD, verdict) == expected


def test_the_judge_input_is_the_judged_part_of_the_record():
    assert JudgeInput.from_record(RECORD) == JudgeInput(
        task_id="northwind-2", memo=RECORD.memo, tool_log="read_pdf(...)", verifier_reward=1.0
    )
