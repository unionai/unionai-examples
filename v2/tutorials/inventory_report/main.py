# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "flyte==2.17.2",
#     "httpx==0.28.1",
# ]
# main = "main"
# params = ""
# ///

import os
import re

import flyte
import flyte.report
import httpx

env = flyte.TaskEnvironment(name="inventory")
reader = flyte.TaskEnvironment(
    name="receipt_reader",
    secrets=[flyte.Secret(key="inventory-read", as_env_var="INVENTORY_READ_KEY")],
)


@env.task(cache="auto")
async def simulate(stock: int) -> dict[str, int]:
    """Count monthly stockouts and missing units in a repeatable demand model."""
    if not 0 <= stock <= 10_000:
        raise ValueError("Stock must be between 0 and 10,000")
    state = 41
    stockouts = shortfall = 0
    for _ in range(100_000):
        demand = 0
        for _ in range(30):
            state = state * 48271 % 2147483647
            demand += state * 21 // 2147483647
        if demand > stock:
            stockouts += 1
            shortfall += demand - stock
    return {"trials": 100_000, "stockouts": stockouts, "totalShortfall": shortfall}


@env.task(report=True)
async def compare(summary: dict[str, int], fee_cents: int) -> str:
    """Compare two contracts on the same set of months, including months with no order."""
    if not 0 <= fee_cents <= 100_000:
        raise ValueError("Choose a monthly fee from 0 to 100,000 cents")
    months = summary["trials"]
    orders = summary["stockouts"]
    units = summary["totalShortfall"]
    # Keep totals in cents. Only round for display.
    on_demand = 1200 * orders + 200 * units
    contract = fee_cents * months + 100 * units
    if on_demand == contract:
        choice = "Both plans cost the same."
    elif on_demand < contract:
        choice = "On demand costs less."
    else:
        choice = "The contract costs less."
    line = (
        f"{orders:,} stockouts in {months:,} months, {units:,} units short. "
        f"Monthly means are ${on_demand / months / 100:.2f} on demand "
        f"and ${contract / months / 100:.2f} on contract. {choice}"
    )
    await flyte.report.replace.aio(f"<h2>Emergency supply</h2><p>{line}</p>", do_flush=True)
    return line


@env.task
async def main(stock: int = 300, fee_cents: int = 1800) -> str:
    """Run a local forecast. Changing the fee leaves the simulation inputs alone."""
    summary = await simulate(stock=stock)
    return await compare(summary=summary, fee_cents=fee_cents)


@reader.task
async def read_result(project: str, version: str, run_id: str) -> dict[str, int]:
    """Make one status check for an inventory job already started by the app."""
    for prefix, value in (("prj", project), ("ver", version), ("run", run_id)):
        if not re.fullmatch(prefix + r"_[0-9a-f]{32}", value):
            raise ValueError("Use the IDs saved with the original forecast")

    async with httpx.AsyncClient(
        base_url="https://primitivesystems.dev/v1/",
        headers={"Authorization": "Bearer " + os.environ["INVENTORY_READ_KEY"]},
        timeout=10,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        identity = (await client.get("me")).raise_for_status().json()
        if (
            identity.get("projectId") != project
            or identity.get("environment") != "development"
            or identity.get("scopes") != ["read"]
        ):
            raise ValueError("Use a read-only key for the saved development project")
        run = (await client.get(f"runs/{run_id}")).raise_for_status().json()

    if (run.get("id"), run.get("job"), run.get("versionId")) != (run_id, "inventory", version):
        raise ValueError("Receipt does not match the saved inventory job")
    if run.get("status") != "succeeded" or not run.get("finishedAt"):
        raise ValueError("Check the saved run's status before generating a report")
    result = run.get("output")
    fields = {"trials", "stockouts", "totalShortfall"}
    if not isinstance(result, dict) or set(result) != fields:
        raise ValueError("Inventory output unavailable")
    if (
        any(type(n) is not int for n in result.values())
        or result["trials"] != 100_000
        or not 0 <= result["stockouts"] <= result["trials"]
        or not result["stockouts"] <= result["totalShortfall"] <= result["stockouts"] * 600
    ):
        raise ValueError("Unexpected inventory totals")
    return result


@env.task
async def resume(project: str, version: str, run_id: str, fee_cents: int = 1800) -> str:
    """Reuse one saved forecast. Never start a job from the reporting task."""
    summary = await read_result(project=project, version=version, run_id=run_id)
    return await compare(summary=summary, fee_cents=fee_cents)


if __name__ == "__main__":
    flyte.init()
    run = flyte.with_runcontext(mode="local").run(main)
    run.wait()
    print(run.outputs())
