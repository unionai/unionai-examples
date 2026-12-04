"""The pieces `train` is assembled from: the failure injections, the hand-off between SkyRL's event loop and
the task's, and the held-out eval's results. No GPU, no cluster."""

import asyncio
import sys
import threading
from pathlib import Path

import flyte.errors
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train as T
from records import FailureInjection, TrialOutcome, TrialSpec


@pytest.fixture
def task_loop():
    """An event loop on its own thread, standing in for the `train` task's loop."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


# --- failure injection -------------------------------------------------------------------------------------


def test_failure_context_carries_only_the_rates():
    assert FailureInjection().context() == {"kill_sandbox_rate": "0.0", "judge_flake_rate": "0.0"}
    assert FailureInjection(kill_sandbox_rate=0.2, judge_flake_rate=0.3).context() == {
        "kill_sandbox_rate": "0.2",
        "judge_flake_rate": "0.3",
    }


def test_mid_step_crash_fires_once_at_the_chosen_point(monkeypatch, tmp_path):
    exits = []

    def exit_(code):
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(T.os, "_exit", exit_)
    crashes = T.InjectedCrashes(FailureInjection(crash_at_step=2, crash_after_trials=10), "run-a", tmp_path)
    for step, done in [(1, 10), (2, 9), (2, 11)]:
        crashes.mid_step(step, done)
    assert exits == []
    with pytest.raises(SystemExit):
        crashes.mid_step(2, 10)
    assert exits == [1]


def test_a_crash_fires_once_per_run_across_attempts_and_again_in_a_new_run(tmp_path):
    failures = FailureInjection(crash_at_step=2, crash_after_trials=10, crash_mode="raise")
    with pytest.raises(flyte.errors.RuntimeSystemError):
        T.InjectedCrashes(failures, "run-a", tmp_path).mid_step(2, 10)  # attempt 0
    T.InjectedCrashes(failures, "run-a", tmp_path).mid_step(2, 10)  # attempt 1, the same run: goes past
    with pytest.raises(flyte.errors.RuntimeSystemError):
        T.InjectedCrashes(failures, "run-b", tmp_path).mid_step(2, 10)  # another run: fires


def test_both_crashes_fire_in_one_run_on_different_attempts(tmp_path):
    """The failures run: the mid-step crash on attempt 0, the crash before step 3's checkpoint on attempt 1."""
    failures = FailureInjection(
        crash_at_step=2, crash_after_trials=10, crash_mode="raise", crash_before_checkpoint_at=3
    )
    attempt0 = T.InjectedCrashes(failures, "run-a", tmp_path)
    attempt0.before_checkpoint(1)
    with pytest.raises(flyte.errors.RuntimeSystemError, match="driver crash"):
        attempt0.mid_step(2, 10)
    attempt1 = T.InjectedCrashes(failures, "run-a", tmp_path)
    attempt1.before_checkpoint(1)  # step 1 again, from its checkpoint
    attempt1.mid_step(2, 10)
    attempt1.before_checkpoint(2)
    with pytest.raises(flyte.errors.RuntimeSystemError, match="after step 3"):
        attempt1.before_checkpoint(3)
    attempt2 = T.InjectedCrashes(failures, "run-a", tmp_path)
    attempt2.before_checkpoint(3)  # step 3 again: goes past
    attempt2.mid_step(2, 10)


# --- the two event loops -----------------------------------------------------------------------------------


def test_on_task_loop_runs_the_coroutine_on_the_task_loop(task_loop):
    async def where():
        return asyncio.get_running_loop()

    async def from_skyrl_loop():
        return await T.on_task_loop(where(), task_loop)

    assert asyncio.run(from_skyrl_loop()) is task_loop


def test_dispatch_runs_trials_on_the_task_loop(task_loop):
    ran_on = []

    async def run(spec, context=None):
        ran_on.append(asyncio.get_running_loop())
        return TrialOutcome(trial_id=spec.trial_id, task_id=spec.task_id, sample_index=spec.sample_index)

    trials = T.Trials(task_loop, {}, rubric=None, scripted=True, context={})
    trials.run = run
    spec = TrialSpec(task_id="northwind-1", sample_index=0, step=1, policy_version="v", seed=1)
    outcome = asyncio.run(trials.dispatch(spec))
    assert outcome.trial_id == spec.trial_id and ran_on == [task_loop]


def test_store_lineage_round_trips_through_the_task_loop(task_loop):
    class MemoryStore:
        def __init__(self):
            self.files, self.loops = {}, []

        async def put(self, name, value):
            self.loops.append(asyncio.get_running_loop())
            self.files[name] = value

        async def get(self, name):
            self.loops.append(asyncio.get_running_loop())
            return self.files.get(name)

    store = MemoryStore()
    lineage = T.StoreLineage(store, task_loop)

    async def go():
        assert await lineage.get(1) is None
        await lineage.put(1, "abc")
        return await lineage.get(1)

    assert asyncio.run(go()) == "abc"
    assert store.files == {"lineage/1.json": {"version": "abc"}}
    assert store.loops and all(loop is task_loop for loop in store.loops)


# --- the held-out eval -------------------------------------------------------------------------------------


class FakeTrials:
    def __init__(self, loop):
        self.loop = loop
        self.context = {"router_ref": "s3://run/router.json", "kill_sandbox_rate": "0.5", "judge_flake_rate": "0.5"}
        self.calls = []

    agent = T.AgentSettings(max_turns=20)

    async def run(self, spec, context=None):
        self.calls.append((spec, context))
        return TrialOutcome(trial_id=spec.trial_id, task_id=spec.task_id, sample_index=spec.sample_index, reward=1.0)


def test_eval_results_are_kept_in_the_order_they_ran(task_loop):
    trials = FakeTrials(task_loop)
    held_out = T.HeldOutEval(trials, store=None, run_seed=0, samples=1)

    async def go():
        await held_out.run("parity", 0, "p", "s3://run/router-parity.json")
        await held_out.run("before training", 1, "v1", trials.context["router_ref"])
        await held_out.run("after training", 5, "final", "s3://run/router-final.json")

    asyncio.run(go())
    assert [(r.label, r.step) for r in held_out.results] == [
        ("parity", 0),
        ("before training", 1),
        ("after training", 5),
    ]
    # Every eval trial runs without injected failures, against the router it was given.
    contexts = {c[1]["router_ref"]: c[1] for c in trials.calls}
    assert all(c["kill_sandbox_rate"] == "0" and c["judge_flake_rate"] == "0" for c in contexts.values())
    assert {r.max_turns for r in held_out.results} == {20}  # the run's own agent settings


def test_before_training_eval_runs_once_on_the_task_loop(task_loop):
    trials = FakeTrials(task_loop)
    held_out = T.HeldOutEval(trials, store=None, run_seed=0, samples=2)
    ran_on = []
    original = trials.run

    async def run(spec, context=None):
        ran_on.append(asyncio.get_running_loop())
        return await original(spec, context)

    trials.run = run

    async def skyrl_loop():
        # Under the fully-async trainer, several prompt groups of step 1 ask at once.
        await asyncio.gather(*(held_out.before_training(1, "v1") for _ in range(4)))
        await held_out.before_training(2, "v2")

    asyncio.run(skyrl_loop())
    assert [r.label for r in held_out.results] == ["before training"]
    assert len(trials.calls) == 8 * 2 and all(loop is task_loop for loop in ran_on)
    assert {c[1]["router_ref"] for c in trials.calls} == {"s3://run/router.json"}


def test_a_retried_train_still_reports_the_evaluation_an_earlier_attempt_ran(task_loop):
    class MemoryStore:
        def __init__(self):
            self.files = {}

        async def put(self, name, value):
            self.files[name] = value

        async def get(self, name):
            return self.files.get(name)

    store = MemoryStore()
    attempt0 = T.HeldOutEval(FakeTrials(task_loop), store, run_seed=0, samples=1)
    asyncio.run(attempt0.run("before training", 1, "v1", "s3://run/router.json"))
    attempt2 = T.HeldOutEval(FakeTrials(task_loop), store, run_seed=0, samples=1)  # resumed past step 1
    asyncio.run(attempt2.run("after training", 20, "final", "s3://run/router-final.json"))
    assert [r.label for r in attempt2.results] == ["after training"]
    assert [r.label for r in asyncio.run(attempt2.all_results())] == ["before training", "after training"]


def test_every_step_1_prompt_group_waits_for_the_before_training_eval(task_loop):
    """Under the fully-async trainer, the prompt groups that ask after the first must not dispatch training
    trials (and so let the weights change) while the before-training eval is still sampling."""
    trials = FakeTrials(task_loop)
    held_out = T.HeldOutEval(trials, store=None, run_seed=0, samples=1)
    original = trials.run

    async def slow_run(spec, context=None):
        await asyncio.sleep(0.2)
        return await original(spec, context)

    trials.run = slow_run
    evals_done_when_released = []

    async def prompt_group():
        await held_out.before_training(1, "v1")
        evals_done_when_released.append(len(held_out.results))

    async def skyrl_loop():
        await asyncio.gather(*(prompt_group() for _ in range(4)))

    asyncio.run(skyrl_loop())
    assert evals_done_when_released == [1, 1, 1, 1]
    assert [r.label for r in held_out.results] == ["before training"]


# --- aborted children --------------------------------------------------------------------------------------


def test_survive_abort_outlasts_every_attempt_train_gets():
    """`train` has retries=3: four attempts. If each of the first three aborts the child it had in flight, the
    fourth still needs a fresh name to run under."""
    import trial

    attempts = T.train.retries.count + 1
    aborted = set(range(attempts - 1))  # the names the first attempts' children ran (and lost) under

    async def call(rerun):
        if rerun in aborted:
            raise flyte.errors.ActionAbortedError("aborted with the parent's failed attempt")
        return rerun

    assert asyncio.run(trial.survive_abort(call)) == attempts - 1
