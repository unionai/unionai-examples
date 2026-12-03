# Train an analyst agent with SkyRL, one sandbox per trial

An agent gets a company's files (a quarterly report, a budget workbook, an inbox, a board deck), a
question, and tools to read them. It writes a short memo with the answer. This example trains a small
open model (Qwen3-4B, thinking mode on) to do that better, with reinforcement learning:

- **SkyRL** runs training on one GPU node, unchanged: FSDP, vLLM, weight sync, checkpoints.
- **Every trial** (one attempt at one task) is a [Harbor](https://github.com/laude-institute/harbor)
  trial in its own **Union VM sandbox**, on a copy-on-write fork of the task's world, built once.
- **Every trial and every judge call is a Flyte action.** If the training task crashes, SkyRL resumes
  from its checkpoint and the trials it already ran come back from Flyte instead of running again.

```
train (GPU node, root of the run) ── build_world ×3 (cached)
  │
  └─ per step, per task, per sample:  trial ──► judge
                                      (CPU pod + sandbox VM)   (CPU pod, cached, traced)
```

[how-it-works.md](how-it-works.md) has the internals and the measurements behind the docs page.

## Files

| File | What it is |
| --- | --- |
| `train.py` | The `train` task (the entry point): SkyRL's loop, every trial a Flyte action, the held-out eval |
| `trial.py` | `build_world` (a world's disk, built once) and the `trial` task (a Harbor trial in a sandbox) |
| `judge.py` | The `judge` task: the LLM judge, cached on (trial, rubric), its API call traced |
| `ops.py` | No-GPU entry points: `smoke`, `rescore`, and `fork_with_rubric` |
| `envs.py` | Settings, the two images, and the task environments |
| `generator.py` | The SkyRL generator that sends each trial to a Flyte action; masking of failed groups |
| `skyrl_exp.py` | SkyRL's experiment with our dataset and generator, and the training config |
| `harbor_union.py` | A Harbor environment provider backed by Union sandboxes (reusable on its own) |
| `analyst_agent.py` | The Harbor agent: token-in/token-out sampling from SkyRL's router, tools over MCP |
| `tools_server.py` | The tools, served by an MCP server inside each sandbox |
| `worlds.py` | The three companies, their files, and 24 tasks as Harbor task directories |
| `records.py` | The records passed between tasks, and the sampling settings every request uses |
| `branch.py` | `branch_trial`: fork a finished trial's sandbox mid-trajectory and try alternatives from there |
| `concurrency.py` | Many scripted trials at once: sandbox start times, throughput, failures and retries |
| `tests/` | Unit tests and a full Harbor trial on a laptop (no cluster) |

## Requirements

- A Union data plane with **Sandbox VMs** and a microVM node pool, and `flyteplugins-union` 0.26.2.
  Size the pool for your concurrency: 16 trials at once with 2 GiB sandboxes need about 5 nodes at 4
  sandboxes each (25% headroom). Without microVM nodes, set `SANDBOX_RUNTIME=gvisor` to run every
  sandbox, world builds included, as a gVisor sandbox.
- One GPU node with 4× L40S (48 GB) and 300 GiB of local disk for `train` (checkpoints, exported weights, vLLM
  and uv caches). Every task names its disk (`disk=` in its `Resources`) rather than relying on cluster
  defaults; the CPU tasks ask for 20 GiB. The held-out evaluation runs on the same node: before
  training on SkyRL's own inference engines, and after training on the final checkpoint, served with vLLM.
- An Anthropic API key for the judge, stored as a Union secret (below).

## Set up

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install "flyte==2.15.1" "flyteplugins-union==0.26.2" "flyteplugins-ray==2.15.1" "harbor==0.27.0" \
  "mcp==2.3.0" "transformers==5.16.1" "anthropic==2.15.0" "httpx==0.29.0"

# A config for your Union control plane, written to ./config.yaml (the CLI looks there first). Images are
# built by Union's remote builder, so nothing is built on your machine.
flyte create config --endpoint dns:///<your-union-host> --project <your-project> --domain development \
  --builder remote

# The judge's API key, as a Union secret. The example looks for `anthropic-api-key`; a secret with another
# name works too, with `export JUDGE_SECRET=<its name>`.
flyte create secret anthropic-api-key        # prompts for the value
# export SANDBOX_RUNTIME=gvisor              # only on clusters without microVM nodes
```

The config looks like this:

```yaml
admin:
  endpoint: dns:///<your-union-host>
image:
  builder: remote
task:
  project: <your-project>
  domain: development
```

`JUDGE_SECRET` and `SANDBOX_RUNTIME` are read on your machine when you launch a run, and every task gets the
same values.

## Run it

Each command prints the run's URL. The run's name is the last part of that URL; steps 4 and 5 take it.

```bash
# `--copy-style all` ships the whole folder: the trial pods import modules the entry points load lazily.

# 1. Everything but the GPU: worlds, sandboxes, tools, verifier, judge, with a scripted policy.
#    Even samples write the reference memo (reward 1), odd samples give up (reward 0).
flyte run --copy-style all ops.py smoke

# 2. Train: 20 GRPO steps, 4 tasks x 4 samples per step, evaluated before and after on a held-out world.
#    The defaults are the configuration that trains: Qwen3-4B with thinking on, up to 12 turns and 2048
#    tokens per turn. (Qwen3-1.7B, or 4B without thinking, starts too close to zero reward to learn from;
#    see the docs page.) `--model`, `--thinking`, `--max_turns` and `--max_tokens_per_turn` change them.
#    `--check_eval_parity` also scores the base weights on the standalone vLLM that serves the final
#    checkpoint, to show the before and after scores compare; `--fully_async` uses SkyRL's fully-async
#    trainer (generation never waits for training).
flyte run --copy-style all train.py train --steps 20

# 3. The same, with failures injected (`FailureInjection` in records.py): the trainer crashes mid-step 2,
#    20% of sandboxes are killed mid-trajectory, 30% of judge tasks fail after the judge call, and the
#    trainer crashes again between step 3's update and its checkpoint. Each crash fires once per run.
#    "crash_mode": "raise" makes the trainer fail with an error; "exit" kills its process instead, which
#    today fails the run, since Flyte doesn't retry a Ray task whose process died.
flyte run --copy-style all train.py train --steps 20 --failures '{"crash_at_step": 2, "crash_after_trials": 10,
  "crash_mode": "raise", "kill_sandbox_rate": 0.2, "judge_flake_rate": 0.3, "crash_before_checkpoint_at": 3}'

# 4. A new rubric for a finished run: every trial re-judged, none run again.
flyte run --copy-style all ops.py rescore --run_name <run-name>

# 5. Or retrain with the new rubric: a fork of the run that reuses step 1's trials (same action names,
#    since `train` is the run's root and trials don't take the rubric) and regenerates the later steps.
#    A fork reruns an existing run with one input changed, which `flyte run` can't express, so it is a
#    small Python entry point (`flyte.rerun(run, recover=True, rubric=...)`).
#    A `--fully_async` run reuses no trials this way: its policy versions include the rubric at every step.
python ops.py fork <run-name>
```

## Tests

The tests import SkyRL's generator interface, so they need SkyRL itself (the same pinned commit the trainer
image uses). They also write the worlds' PDF, spreadsheet and slide files and read them back, so they need the
packages the world image has (`WORLD_PACKAGES` in `envs.py`). `PYTHONPATH=tests` lets one test module import
helpers from another.

```bash
uv pip install pytest "skyrl[skyrl-train] @ git+https://github.com/NovaSky-AI/SkyRL@03a1e43b28046fc1cd53f38c0cc82a7c00b0f64f" \
  "reportlab==4.4.4" "openpyxl==3.1.5" "python-pptx==1.0.2" "pypdf==6.1.1"
PYTHONPATH=tests pytest tests/
```

In a local venv, `test_tools_over_mcp` fails and the other tests pass. The tool server needs mcp 1.x, as in the
sandbox, and the client needs mcp 2.x, and one venv cannot hold both.

`test_replay_identity.py` computes action names with the SDK's own code and checks that a retried
trainer gets the same trials back in any order, and that a new rubric keeps step 1's trials and replaces
the later ones. `test_trial_local.py` runs a whole Harbor trial against a local directory standing in for
the sandbox. `test_train_hooks.py` covers the pieces `train` is assembled from: the failure injections, the
hand-off between SkyRL's event loop and the task's, and the held-out eval.

## What happened when we ran it

The [docs page](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/) walks through
the runs: what training changed on the held-out world, and what each injected failure cost.
