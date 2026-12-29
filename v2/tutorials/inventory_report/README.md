# Compare two emergency supply plans with one inventory forecast

A store starts each month with 300 units. When it runs short, it can place one rush order for $12 plus $2 per missing unit, or pay $18 every month plus $1 per missing unit. Which plan costs less on average?

## Run locally

Use Python 3.12 or 3.13, `uv` and the [repository setup](../../../CONTRIBUTING.md#testing-your-example). With a virtual environment active, run these from the repository root.

```sh
make test-preview FILE=v2/tutorials/inventory_report/main.py
make test-local FILE=v2/tutorials/inventory_report/main.py
```

The first command checks discovery. The second installs the script dependencies and runs the full calculation locally. No account, external job or secret is needed.

## Read the report

`simulate` draws 30 days of synthetic demand per month, each from zero to 20 units. The fixed seed gives 49,415 stockouts and 1,319,085 missing units over 100,000 months. `compare` prices both plans using those totals. It includes months without a rush order and rounds only for display.

Expect **$32.31 on demand and $31.19 on contract** per month. Look for `report.html` under the local run path printed by Flyte. Now raise the monthly fee to $20 with the Flyte CLI installed in your environment.

```sh
flyte run --local v2/tutorials/inventory_report/main.py main --fee_cents=2000
```

The contract now costs **$33.19** per month. The fee belongs to the [report task](https://www.union.ai/docs/v2/union/user-guide/tasks/task-programming/reports/), so changing it leaves the [simulation cache key](https://www.union.ai/docs/v2/union/user-guide/tasks/task-configuration/caching/) unchanged. Try `--stock=600` to cover the maximum possible demand.

## Optional · Reuse a completed forecast from Primitive

Skip this section to run the whole tutorial with Flyte alone. Use `resume` when your app already has a completed forecast and you want to change the fee without repeating the simulation.

Primitive Systems maintains the external service and the [TypeScript inventory example](https://github.com/primitivesystemsdev/examples/blob/59a3d6674945484f258692d3c283a6780569455d/jobs/inventory.ts). Use a synthetic run you own with 100,000 trials. Check the user's access in the app before loading the saved request. Read access covers the project and environment. The result alone cannot tell you who requested the forecast or which stock level they chose.

Use the project, version and run IDs from that same request. The local `resume` check used responses from the API handlers with synthetic data. It produced the same HTML report as `main`. Authentication against the live service hasn't been tested here.

Only `read_result` requests the [Flyte secret](https://www.union.ai/docs/v2/union/user-guide/tasks/task-configuration/secrets/) `inventory-read`. For local execution, supply `INVENTORY_READ_KEY` through your environment using a development key with just the `read` scope. Keep the key out of task arguments. With the saved IDs in shell variables, this optional command reads the project identity and checks the run once.

```sh
flyte run --local v2/tutorials/inventory_report/main.py resume \
  --project="$PROJECT_ID" --version="$VERSION_ID" --run_id="$RUN_ID"
```

A missing result, unfinished run or mismatched receipt stops the report. Check the original run before trying again. The reader makes only GET requests.
