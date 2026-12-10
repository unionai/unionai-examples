# /// script
# requires-python = "==3.13"
# dependencies = [
#    "flyte>=2.0.0b52",
# ]
# main = "main"
# params = ""
# ///

# {{docs-fragment import-and-env}}
from datetime import timedelta

import flyte
import flyte.errors

env = flyte.TaskEnvironment(name="retries", resources=flyte.Resources(cpu=1, memory="250Mi"))
# {{/docs-fragment import-and-env}}


async def fetch_from_flaky_upstream() -> str:
    """Stand-in for a call to an unreliable external service."""
    return "ok"


# {{docs-fragment retry-count}}
@env.task(retries=3)
async def call_service() -> str:
    # retries=3 -> up to 4 attempts (1 original + 3 retries).
    # Each retry runs in a fresh pod, so nothing from the failed attempt carries over.
    return await fetch_from_flaky_upstream()
# {{/docs-fragment retry-count}}


# {{docs-fragment retry-backoff}}
@env.task(
    retries=flyte.RetryStrategy(
        count=5,
        backoff=flyte.Backoff(
            base=timedelta(seconds=10),  # first retry waits 10s
            factor=2.0,                  # then 20s, 40s, 80s, ...
            cap=timedelta(minutes=5),    # never wait longer than 5m between retries
        ),
    ),
)
async def call_flaky_api() -> str:
    # The delay before the n-th retry (0-indexed) is min(base * factor**n, cap).
    # Backoff gives a recovering downstream room to breathe instead of hammering it.
    return await fetch_from_flaky_upstream()
# {{/docs-fragment retry-backoff}}


# {{docs-fragment non-recoverable}}
@env.task(retries=3)
async def validate_and_process(x: int) -> str:
    if x < 0:
        # A negative input will never succeed, so don't waste the retry budget on it.
        # NonRecoverableError fails the action on attempt #1 — no retries are consumed.
        raise flyte.errors.NonRecoverableError(
            f"Input x={x} is negative — retrying will not help."
        )
    return f"processed({x})"
# {{/docs-fragment non-recoverable}}


# {{docs-fragment system-retries}}
@env.task(retries=flyte.RetryStrategy(count=3, on_system_error=2))
async def train_on_gpu() -> str:
    # count=3 -> up to 3 retries of user failures (an exception, an OOM kill, a timeout).
    # on_system_error=2 -> the platform retries its own failures (a lost node, a spot
    # preemption) at most twice for this task.
    return await fetch_from_flaky_upstream()
# {{/docs-fragment system-retries}}


# {{docs-fragment system-retries-backoff}}
@env.task(
    retries=flyte.RetryStrategy(
        count=3,
        on_system_error=flyte.RetryStrategy(
            count=2,
            backoff=flyte.Backoff(base=timedelta(seconds=30)),  # wait 30s before each system retry
        ),
    ),
)
async def train_on_gpu_paced() -> str:
    return await fetch_from_flaky_upstream()
# {{/docs-fragment system-retries-backoff}}


# {{docs-fragment no-system-retries}}
@env.task(retries=flyte.RetryStrategy(count=0, on_system_error=0))
async def run_once() -> str:
    # One attempt, whatever the failure: no user retries and no system retries.
    return await fetch_from_flaky_upstream()
# {{/docs-fragment no-system-retries}}


# {{docs-fragment override-retries}}
@env.task
async def nightly_refresh() -> list[str]:
    # More user retries for this call only. The system retry limit stays at the platform default.
    patient = await call_service.override(retries=6)()

    # Fewer user retries and no system retries for this call only.
    strict = await call_service.override(
        retries=flyte.RetryStrategy(count=1, on_system_error=0),
    )()

    # Keep the task's user retries and lower only its system retries.
    capped = await train_on_gpu.override(
        retries=flyte.RetryStrategy(count=3, on_system_error=1),
    )()
    return [patient, strict, capped]
# {{/docs-fragment override-retries}}


# {{docs-fragment run}}
if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(validate_and_process, x=-5)
    print(run.name)
    print(run.url)
    run.wait()
# {{/docs-fragment run}}
