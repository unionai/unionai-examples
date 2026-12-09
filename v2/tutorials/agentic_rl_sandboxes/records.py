"""The records that travel between the trainer, the trials and the judge, and the settings they share.

Plain Pydantic models and constants with no heavy imports, so every image (the GPU trainer, the CPU trial
and judge pods) can load them. They are Flyte task inputs and outputs, which is what makes them durable:
a finished trial's `TrialRecord` is stored with its action and comes back on a replay.
"""

from __future__ import annotations

import hashlib
from typing import Optional

from pydantic import BaseModel, ConfigDict

# Sent with every request to the policy, so any server samples the same way: SkyRL's engines during training,
# and a standalone vLLM serving the final checkpoint. Explicit values override a model's or a server's defaults.
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}


class InfrastructureError(RuntimeError):
    """The sandbox or the model server failed, not the agent. The trial is retried, not scored."""


def trial_seed(run_seed: int, step: int, task_id: str, sample_index: int) -> int:
    """A trial's sampling seed: the same on every replay, different for every (step, task, sample)."""
    h = hashlib.sha256(f"{run_seed}|{step}|{task_id}|{sample_index}".encode()).hexdigest()
    return int(h[:8], 16)


# {{docs-fragment trial-spec}}
class TrialSpec(BaseModel):
    """Everything that decides what a trial does. Equal specs are the same trial (and the same action)."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    sample_index: int
    step: int
    policy_version: str
    seed: int
    rerun: int = 0  # 0 unless the action was aborted along with a failed trainer attempt: see trial.survive_abort

    @property
    def trial_id(self) -> str:
        return f"s{self.step}-{self.task_id}-n{self.sample_index}"


# {{/docs-fragment trial-spec}}


class TrialRecord(BaseModel):
    """What one trial produced: the tokens to train on, the memo, and the verifier's verdict."""

    trial_id: str
    task_id: str
    sample_index: int
    step: int
    prompt_ids: list[int] = []
    response_ids: list[int] = []
    loss_mask: list[int] = []
    logprobs: list[float] = []
    stop_reason: str = "error"
    verifier_reward: float = 0.0
    memo: str = ""
    tool_log: str = ""  # one line per tool call, for the judge
    tool_calls: list[dict] = []  # {"turn", "name", "arguments"}: what a branch replays
    turns: int = 0
    seconds: float = 0.0
    sandbox_start_s: float = 0.0
    sandbox_startup: dict = {}  # submit / ready / connect seconds, from the sandbox SDK
    failure: Optional[str] = None  # timeout | error (infrastructure failures are retried, not recorded)


def split_prompt_response(
    tokens: list[int], loss_mask: list[int], logprobs: list[float]
) -> tuple[list[int], list[int], list[int], list[float]]:
    """Splits a token-in/token-out trajectory where the model's first token is: SkyRL trains on (prompt,
    response). Returns the prompt ids, then the response's ids, loss mask and log-probabilities."""
    first = loss_mask.index(1) if 1 in loss_mask else len(tokens)
    return tokens[:first], tokens[first:], loss_mask[first:], logprobs[first:]


class FailureInjection(BaseModel):
    """Failures to inject into a training run, to show what each one costs. All off by default.

    The trainer's crashes fire once per run (train.InjectedCrashes); a killed sandbox and a failed judge task
    happen on that trial's or judge's first attempt only. Either way, the retry runs clean.
    """

    crash_at_step: int = -1  # the trainer dies mid-step at this step...
    crash_after_trials: int = 10  # ...once this many of the step's trials have finished
    # "exit": the process dies, as on an out-of-memory kill. Flyte doesn't retry a Ray task whose process died,
    # so a run that should recover uses "raise": the task fails with an error and is retried.
    crash_mode: str = "exit"
    crash_before_checkpoint_at: int = -1  # the trainer dies after this step's update, before its checkpoint
    kill_sandbox_rate: float = 0.0  # fraction of trials whose sandbox is killed mid-trajectory
    judge_flake_rate: float = 0.0  # fraction of judge tasks that fail after the judge call returned

    def context(self) -> dict[str, str]:
        """The rates trial and judge tasks read from `flyte.custom_context` (not part of their identity)."""
        return {"kill_sandbox_rate": str(self.kill_sandbox_rate), "judge_flake_rate": str(self.judge_flake_rate)}


class Rubric(BaseModel):
    """How a trial is judged. An input to `judge` only: changing it re-runs judging, never a trial."""

    name: str = "v1"
    verifier_weight: float = 0.5  # reward = w * verifier + (1 - w) * judge
    extra_criteria: list[str] = []


RUBRIC_V2 = Rubric(
    name="v2-concise-and-cited",
    verifier_weight=0.4,
    extra_criteria=[
        "The memo is under 120 words.",
        "Names the page, sheet or email the figure came from, not only the file.",
    ],
)


class JudgeInput(BaseModel):
    """The part of a trial the judge reads. Small on purpose: it is the judge's cache key."""

    task_id: str
    memo: str
    tool_log: str
    verifier_reward: float

    @classmethod
    def from_record(cls, record: TrialRecord) -> JudgeInput:
        return cls(task_id=record.task_id, memo=record.memo, tool_log=record.tool_log,
                   verifier_reward=record.verifier_reward)  # fmt: skip


class JudgeResult(BaseModel):
    task_id: str
    rubric: str
    score: float  # fraction of criteria met
    reward: float
    criteria: list[dict] = []
    response_id: str = ""  # the API response that produced this verdict


class TrialOutcome(BaseModel):
    """A trial plus its judgment: what the generator hands to SkyRL."""

    trial_id: str
    task_id: str
    sample_index: int
    prompt_ids: list[int] = []
    response_ids: list[int] = []
    loss_mask: list[int] = []
    logprobs: list[float] = []
    stop_reason: str = "error"
    verifier_reward: float = 0.0
    judge_score: float = 0.0
    reward: float = 0.0
    failure: Optional[str] = None  # infra (sandbox or model server, retries spent) | timeout | error
    turns: int = 0
    seconds: float = 0.0

    @classmethod
    def from_record(cls, record: TrialRecord, verdict: Optional[JudgeResult] = None) -> TrialOutcome:
        """The trial's tokens and verifier reward, with the judge's score and the combined reward if it was judged
        (0 otherwise)."""
        shared = ("trial_id", "task_id", "sample_index", "prompt_ids", "response_ids", "loss_mask", "logprobs",
                  "stop_reason", "verifier_reward", "failure", "turns", "seconds")  # fmt: skip
        outcome = cls(**{name: getattr(record, name) for name in shared})
        if verdict is not None:
            outcome.judge_score = verdict.score
            outcome.reward = verdict.reward
        return outcome


class EvalResult(BaseModel):
    """The held-out world, scored once: before training, or after it on the final checkpoint."""

    label: str  # "before training" or "after training"
    checkpoint_step: Optional[int] = None  # for "after training": the checkpoint whose weights were served
    sampling: dict = {}  # what every request sent: identical before and after, by construction
    max_turns: int = 0
    world: str
    step: int
    mean_reward: float
    mean_verifier: float
    per_task: dict[str, float]
    trials: int


class StepLog(BaseModel):
    step: int
    policy_version: str
    mean_reward: float
    mean_verifier: float
    mean_judge: float
    masked_groups: int
    failed_trials: int
    seconds: float
    attempt: int


class TrainSummary(BaseModel):
    steps: list[StepLog]
    evals: list[EvalResult] = []
    model: Optional[str] = None  # where the trained weights were exported (a Flyte Dir path)
    attempts: int = 1
