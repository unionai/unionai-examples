# How the analyst example works

This page has the internals and the measurements behind the tutorial [Train an analyst agent with SkyRL](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/): how a trial runs, how the judge and the trainer work, and each injected failure in detail. The tutorial has the overview, the commands, and the essential code. The [README](README.md) has the setup.

## The worlds and tools

The example has three fictional companies. Each one is a **world**: the shared drive an analyst would have, generated from a fixed set of facts, so every question has a known answer.

| File | Format | What makes it hard |
| --- | --- | --- |
| `reports/Q3-report.pdf` | A PDF | Revenue and cost of goods sold (COGS) by region, in a table |
| `finance/budget-FY26.xlsx` | A workbook with live formulas | Totals are formulas, so a reader that doesn't compute them sees nothing |
| `mail/inbox.mbox` | An inbox | The CFO restates one region's COGS. An earlier email has a wrong preliminary number |
| `decks/board-update.pptx` | A slide deck | Still shows the figure from before the restatement |

The model works through tools served by an MCP server inside the sandbox ([`tools_server.py`](tools_server.py)), among them `search`, `read_pdf`, `read_sheet`, `search_mail`, `read_mail`, `read_slides`, and `write_file`. `search` finds the places that contain every word of the query, in any order. When nothing matches, it lists the world's files and the tool that opens each. The trial ends with `submit(answer, memo)`, which saves the memo with its `Answer:` line.

For the East region margin question, the CFO restated the region's cost of goods sold by email after the report went out. The right answer uses the restated figure, 36.1%. A memo that stops at the PDF gets 40.2% and scores 0 on the check.

### Choosing the model

By default, `train` uses Qwen3-4B with thinking on, up to 12 turns of 2,048 tokens each. GRPO learns only from groups whose trials score differently. In the first baselines, Qwen3-1.7B and Qwen3-4B both scored close to 0 on the held-out world, with mixed rewards in almost no group, so there was little to learn from. With the tool changes described in [The worlds and tools](#the-worlds-and-tools), Qwen3-4B with thinking scored 0.38, with mixed rewards in every held-out task and every training group of the first step.

## One trial

A trial is a Harbor trial whose environment is a Union.ai sandbox. Harbor defines the trial, and SkyRL ships an integration with it. A Harbor task is a directory with the instructions, the environment setup, and a verifier script that writes `reward.json`. The Union.ai side is one class, `UnionSandboxEnvironment` in [`harbor_union.py`](harbor_union.py), a Harbor `BaseEnvironment` provider. Harbor agents and verifiers run unchanged, and so do tasks, except that the provider starts from a world disk where a task would name a Docker image (see [Bring your own world](#bring-your-own-world)). The verifier still runs inside the sandbox after the agent stops.

Without Harbor, a Flyte task that calls the sandbox API directly gets the same durability: the trial is still an action, and its sandbox is a child action.

![A trial action in the Union.ai console's action tree, expanded to show its one child action, the sandbox session sbx-s0-halcyon-1-n1, which is outlined.](images/ui-trial-sandbox.png)

In the console, each `trial` action has its sandbox session under it as a child action.

The provider's `start` opens one session on a copy-on-write fork of the world disk. The tutorial shows it under [A trial in a sandbox](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/#a-trial-in-a-sandbox).

Harbor's calls map onto the sandbox one to one:

| Harbor | Union.ai sandbox |
| --- | --- |
| `start` | `env.session(name, volume=<world disk>)`, a copy-on-write fork |
| `exec` | `session.run(["/bin/bash", "-c", command], check=False)` |
| `upload_*`, `download_*` | `session.fs` (directories travel as one tar file) |
| `stop` | Close the session |
| `get_tunnel_url(port)` | `session.port_url(port)` |

A failure of the sandbox itself raises `InfrastructureError`, so the trial is retried instead of scored 0. A command that fails is a normal result: it goes back to the model as text. The provider's `exec` shows the split. It runs the command with `check=False` and returns its exit code to the agent, and it turns a `SandboxSessionError`, which includes `SandboxSessionEnded`, into `InfrastructureError`.

The `trial` task that runs a Harbor trial with this provider is in [`trial.py`](trial.py), and the tutorial shows it under [The trial task](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/#the-trial-task).

The agent, `AnalystAgent` in [`analyst_agent.py`](analyst_agent.py), keeps the conversation as token ids from start to finish and never turns text back into tokens, so training sees exactly the tokens the model saw and wrote. This is called token in, token out (TITO). Each token also gets a **loss mask** value: 1 for tokens the model wrote, which are trained on with the log-probabilities vLLM returned, and 0 for tool results and chat-template text, which the model only read. The agent stores the tokens, the mask, and the log-probabilities in Harbor's `AgentContext.metadata` under `tito_tokens`, `tito_loss_mask`, and `tito_logprobs`.

In the first baselines, the model repeated the same search until it ran out of turns. To keep the model from looping, the agent remembers each tool call in a trial. If the model repeats a call exactly (same tool, same arguments), the agent doesn't run it again: it returns the earlier result with a note saying it's a repeat. A call that changes the sandbox, such as writing a file, adding a note, or submitting, clears that memory, because earlier results may be out of date.

Here is a trial from late in a training run, `s18-marlow-4-n0`, on a task that asks how far a region's Q3 revenue was from plan:

```text
search({"query": "West Q3 revenue plan"})
read_sheet({"path": "finance/budget-FY26.xlsx", "sheet": "Plan", "cell_range": "A:A"})
read_sheet({"path": "finance/budget-FY26.xlsx", "sheet": "Plan", "cell_range": "B:B"})
submit({"answer": "4.6", "memo": "The West Q3 revenue exceeded the plan by 4.6%. ..."})
```

The memo it saved:

```text
The West Q3 revenue exceeded the plan by 4.6%. The actual revenue of $41.1M (report) compared to the planned
$39.3M (budget workbook) resulted in a 4.6% variance. Files used: quarterly report, budget workbook.

Answer: 4.6
```

The verifier scored it 1.0.

### The world disk

Each world is built once by `build_world` in [`trial.py`](trial.py), in a sandbox that can reach PyPI and nothing else. The build installs the tool packages, generates the files, checks that every task's reference memo passes the verifier, and commits the disk. The task is cached, so later runs reuse the disk.

The build sandbox runs only this script, never model output. Trial sandboxes have no network at all. [Save and fork disks](https://www.union.ai/docs/v2/union/user-guide/vm-sandboxes/persist-and-fork/) covers how commit and fork work.

### Bring your own world

If your worlds ship as container images, one per world with its MCP servers inside, you can't hand the image to a session. `SandboxEnvironment(image=...)` raises in both runtimes, and every session starts from the platform's base. Two approaches work instead:

- Turn the image's build steps into a script, run it once in a sandbox with network access, and commit the disk, as `build_world` does. Each trial forks the disk. This works for images that are package installs and files on top of the base.
- Run the image under Docker inside a microVM. A microVM has its own kernel and can run a Docker daemon; a gVisor sandbox can't. Docker's storage driver needs a disk image of its own, and the daemon must use iptables. See [Limits and errors](https://www.union.ai/docs/v2/union/user-guide/vm-sandboxes/limits/).

The tradeoff is where the setup time goes:

- A forked disk has the world ready when the session starts, with no image pull per trial, but you maintain the setup script alongside the image.
- Docker in a microVM runs the image unchanged, but each trial pays for starting the daemon and the container, and for pulling the image unless its layers are already on the disk.

## Judging

A trial's reward has two parts:

- A **verifier** is a script that checks the answer. Here it reads the memo's `Answer:` line and compares it with the known value. Harbor copies it into the sandbox only after the agent stops, so the agent never sees it.
- A **judge** is an LLM that grades the memo against a **rubric**, a list of yes-or-no criteria. For the East region task: uses the CFO's restated COGS, doesn't use the preliminary estimate, states about 36.1%, names its files, and makes no unsupported claims.

The reward is half the verifier's score plus half the fraction of criteria met.

The `judge` task, its traced API call, and its cache are in [`judge.py`](judge.py), and the tutorial shows them under [The judge](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/#the-judge). In that code:

- `@flyte.trace` records the judge call's result as soon as it returns. If the `judge` task then fails, its retry replays the recorded result instead of calling the API again. See [Traces](https://www.union.ai/docs/v2/union/user-guide/tasks/task-programming/traces/).
- `cache=flyte.Cache(...)` keys the verdict on the trial and the rubric. Judging the same trial with the same rubric again, in any run, makes no API call. The salt changes when the prompt, the judge model, or the verdict schema changes, because `cache="auto"` hashes only the task's own code. See [Caching](https://www.union.ai/docs/v2/union/user-guide/tasks/task-configuration/caching/).
- The empty-memo check returns 0 without a call. Without it, criteria like "makes no unsupported claims" are true of an empty memo, and the judge rewards giving up. In our first smoke runs, memos that gave up still scored up to 0.4. With the check in place, giving up scores 0, and the worked reference memos still score well.

## Training

The core of the `train` task is in [`train.py`](train.py), and the tutorial shows it under [The trainer](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/#the-trainer).

`UnionExp` in [`skyrl_exp.py`](skyrl_exp.py) overrides the two hooks SkyRL documents for custom environments, the dataset and the generator:

```python
class UnionExp(BasePPOExp):
    def get_train_dataset(self):
        return TaskDataset(self.task_ids)

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        self.generator = self.make_generator(cfg, tokenizer, inference_engine_client)
        return self.generator
```

The generator, `UnionTrialGenerator` in [`generator.py`](generator.py), is a SkyRL `GeneratorInterface`. Each step, SkyRL hands its `generate` method a batch of tasks. It turns the batch into trial specs, runs them all, and returns tokens, loss masks, and rewards.

By default, SkyRL trains synchronously: each step generates its trials, updates the model, then moves on. With `--fully_async`, SkyRL's fully asynchronous trainer overlaps the two. Half the GPUs keep generating trials while the other half train, so a trial may come from a model a few updates behind the one being trained, and generation never waits for training. On long runs that keeps the GPUs busier.

The generator is the same in both modes. Each trial records which model produced it in `policy_version`. In synchronous mode that's a hash of the base model and every earlier step's rewards. In asynchronous mode, where steps overlap, it's a hash of the base model, the step and the rubric. A trial samples each turn from the weights live at that moment, so even a step-1 trial can finish on weights trained with the rubric's rewards.

We ran a two-step asynchronous run and crashed it on purpose before step 1's checkpoint. The retry started from the beginning and finished with both updates applied. Asynchronous training also saves one extra checkpoint at the end of an epoch without training, labelled `global_step_3` in this run, so `train` chooses the final checkpoint by the number of updates it holds (2) and ignores the label.

SkyRL asks for the generator on every trainer attempt, once its inference engines are up. `new_generator` in [`train.py`](train.py) publishes the address of SkyRL's vLLM router for the trials, then hands SkyRL the generator.

Each spec the generator dispatches becomes a `trial` action and then a `judge` action. SkyRL's loop runs in a worker thread, so `Trials.dispatch` in [`train.py`](train.py) hands each trial to the `train` task's own event loop, where the Flyte controller lives.

`trial_and_judge` in [`trial.py`](trial.py) runs in the trainer's process and launches the `trial` action, then the `judge` action. It wraps each in `survive_abort`, which runs an action again under a new name if a failed trainer attempt aborted it (see [The trainer crashes in the middle of a step](#the-trainer-crashes-in-the-middle-of-a-step)).

### A trial's identity

Flyte knows a finished trial by its inputs. For a retried trainer to get its finished trials back, the inputs must be the same on the retry, and they must differ whenever the trial should really run again. `TrialSpec` in [`records.py`](records.py) holds those inputs:

- `seed` is a hash of the run's seed, the step, the task, and the sample. It seeds the model's sampling.
- `policy_version` is a hash of the run's history. The first version comes from the base model and the run's seed. Each next version comes from the one before it plus the step's rewards. Under a different rubric, step 1's trials keep their specs and the later ones change, because the rewards differ.
- The address of the vLLM server is not an input. It changes on every trainer attempt, so it travels in `flyte.custom_context`, which is not part of an action's identity.

[`tests/test_replay_identity.py`](tests/test_replay_identity.py) checks these rules without a cluster. It computes action names with the SDK's own code and checks that trials dispatched in a different order get the same names.

### Failed trials

A trial whose retries are spent comes back failed, and the step goes on. The generator then masks it, which means training ignores its tokens. `mask_failed_groups` in [`generator.py`](generator.py) applies this rule:

- A trial whose retries are spent is labeled `infra` (the sandbox or model server failed) or `error`, and either one masks its whole group. Dropping one trial would skew the group's average.
- Two or more timeouts in a group mask the group. One timeout masks only that trial.

The step's metrics average the rewards of the trials that finished, as they were scored, and count masked groups and trials separately. The retries are Flyte retries of the trial action, so they survive the loss of the trial's pod or of the trainer. A sandbox failure raises `InfrastructureError` and is retried, so it never shows up as a 0 reward. Every attempt is a record in the UI, with its logs.

### Results in detail

The 128-trial evaluation is the measure of learning. It served the base Qwen3-4B and the clean run's step-20 export with vLLM on the 8 held-out tasks, 16 samples each, with the same sampling and agent settings and rubric v1.

| | Mean reward | Verifier passes | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base Qwen3-4B | 0.37 | 52/128 | 0.53 | 0.45 | 0.09 | 0.88 | 0.56 | 0.27 | 0.06 | 0.08 |
| After 20 steps | 0.46 | 66/128 | 0.75 | 0.63 | 0.13 | 0.88 | 0.32 | 0.71 | 0.14 | 0.09 |
| Difference | +0.09 | | +0.22 | +0.19 | +0.04 | −0.01 | −0.24 | +0.44 | +0.08 | +0.01 |

We measured these results before a later change to the agent: it now runs a turn's other tool calls before `submit`, and a `submit` that fails no longer ends the trial.

The paired difference over the 8 tasks is +0.09, with a 95% interval of −0.08 to +0.26: a small gain that isn't significant at this size. Six tasks improved, one held, and one, halcyon-5 (the total operating expense), got worse.

The 32-trial evaluations inside the training runs are noisier. Two of them scored the same base weights on the same trials at 0.35 and 0.46, so at that size a before/after difference has to clear about ±0.19. The gains inside both training runs were within that band. The evaluation before training runs on SkyRL's inference engines and the one after on vLLM. `--check_eval_parity` scores the base weights on both; for Qwen3-4B with thinking they agreed within the same interval.

The training reward per step is flat, and isn't a learning curve: each step samples 4 different tasks, so it tracks how hard those tasks are. The clean run had no failed trials and no masked groups.

### Scaling the trial tier

A step can't start its update until its trials are back, so rollout throughput, not trainer speed, bounds how fast an agentic RL run goes. In the clean run, a step took about 1.3 minutes of trials plus SkyRL's update and weight sync.

A load test ran 40 trials at a time on 40 sandbox slots, with a scripted policy and no judge. Trials finished at about 110 a minute, each with one attempt and one sandbox session, and none were lost. The run kept every sandbox slot busy. Most sandboxes were ready in about a second, but a few took nearly 3 minutes: they most likely waited for a slot to free up. Size the pool above your trials in flight to avoid that wait; the [README](README.md) suggests about a quarter more slots than trials. The ready time covers leasing a slot, forking the world disk, and booting, with no split between them.

## What we broke and what happened

Every injection is a field of `train`'s `failures` input (`FailureInjection` in [`records.py`](records.py)), or a flag of `smoke`, and each is off by default. The sandbox and judge failures fire on an action's first attempt. The trainer crashes fire once per run, the first time the run reaches their point. Either way the retry runs clean, so what you measure is the recovery.

### The trainer crashes in the middle of a step

**What we broke:** with `"crash_at_step": 2, "crash_after_trials": 10, "crash_mode": "raise"`, the trainer raises an error partway through step 2, once some of its trials are back. The generator calls `mid_step` in [`train.py`](train.py) each time a trial comes back. A marker on the GPU node's disk makes each crash fire once per run, and the retry lands on the same node, so it goes past the crash.

![An illustration of the injected crash. Step 2, first attempt: 10 trials finished and 6 still running when the trainer crashes. Flyte retries the trainer on the same GPU node, SkyRL reloads its step-1 checkpoint and asks for step 2 again. On the retry, the 10 finished trials come back from Flyte's record without running, and the 6 that were in flight run again.](images/driver-crash.svg)

Recovery comes from two places:

- Steps come back through SkyRL. The trainer saves a checkpoint after every step and resumes from the latest one. The `train` task runs on a reusable environment, `flyte.ReusePolicy(replicas=1, idle_ttl=900, scope="run")`, so its retry lands on the same GPU node with the same image. SkyRL re-creates its workers and reloads the model. See [Reusable containers](https://www.union.ai/docs/v2/union/user-guide/tasks/task-configuration/reusable-containers/).
- Trials and judge calls come back through Flyte. SkyRL asks for step 2 again, and the generator sends the same specs. Flyte returns the trials that had finished, with their verdicts, without running them. The raise aborted the trials still in flight, and `survive_abort` runs them again with `rerun` raised by one.

`survive_abort` in [`trial.py`](trial.py) wraps every `trial` and `judge` call. The tutorial shows it under [Reruns after a trainer crash](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/#reruns-after-a-trainer-crash).

Trials in flight behave differently depending on how the trainer fails. When the task raises, Flyte aborts its trials in flight, and an aborted action can't run again under the same name, which is why `survive_abort` gives each a new one. When the process dies without raising, its trials keep running and an ordinary task's retry attaches to them. A small CPU-only test showed both: on exit, the running children kept running and the retry attached to them; on raise, they were aborted and ran again under new names. Finished children came back from the record both times. The trainer here is a Ray task, which isn't retried after its process dies (see the tutorial's [Limits](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/#limits)), so the failures run makes it raise.

**What happened:** the failures run succeeded on its third attempt. On the retry, step 2's 12 finished trials came back without running, and the 4 that the crash had aborted ran again under new names, all successfully.

### A sandbox dies mid-trajectory

**What we broke:** with `kill_sandbox_rate`, a trial cancels its own sandbox at turn 2 on its first attempt. The next command raises `SandboxSessionEnded`, which the provider turns into `InfrastructureError`.

**What happened:** in a smoke run with a scripted policy, 7 of 16 sandboxes were killed. Each of those trials failed with `InfrastructureError`, was retried by Flyte on a fresh fork of the world, and finished. No trial was lost.

A second smoke run, at twice the kill rate, gave the same result: every trial whose sandbox was killed was retried and succeeded, and none were lost or recorded as failed.

### The judge fails after its API call

**What we broke:** with `judge_flake_rate`, a share of `judge` tasks raise right after `call_judge` returns, on its first attempt.

**What happened:** in the same smoke run, the judge tasks that failed this way each logged one API call on the first attempt and none on the retry, and the verdict each retry stored carries the response id of the first attempt's call. Each judged trial cost one API call, however many attempts its judge task took.

In the failures run, 56 judge tasks failed after their API call returned and were retried. Each has exactly one `call_judge` trace: the retry replayed the verdict instead of paying for it again. The run made 239 API calls for 337 judge tasks; the memos with no `Answer:` line scored 0 without a call.

### A training step runs again

**What we broke:** `"crash_before_checkpoint_at"` makes the trainer raise after a step's update and before its checkpoint is written. In the failures run it fired on step 3: the retry resumed from step 2's checkpoint, SkyRL applied step 3's update again, and the step's trials came back from Flyte in under a second. The numbers below come from a separate two-step run with `"crash_before_checkpoint_at": 1`.

**What happened:** with no step-1 checkpoint, SkyRL ran step 1 again on the retry. Its trials came back from Flyte in under a second, with the same policy version and action names. The first attempt's update was lost with its process, and the retry applied step 1 again, so the final checkpoint holds exactly 2 updates. The 48 trials the first attempt had finished came back without running. The run used a smaller model that scored nothing, so it shows the recovery, not learning.

## Re-score with a new rubric

`rescore` in [`ops.py`](ops.py) reads every finished trial back from a run's actions with `flyte.remote.Action` and calls `judge` on each with the new rubric. The tutorial shows it under [A new rubric](https://www.union.ai/docs/v2/union/tutorials/reinforcement-learning/agentic-rl-skyrl/#a-new-rubric).

The default new rubric, `RUBRIC_V2`, weights the verifier at 0.4 and adds two criteria: the memo is under 120 words, and it names the page, sheet, or email the figure came from.

**What happened:** re-scoring a smoke run read every trial back and ran none of them again, and only the memos with an answer took an API call. Then we re-scored the clean 20-step run's 384 trials with `RUBRIC_V2`, and with its own rubric again. No trial ran again either time.

Under `RUBRIC_V2`, every `judge` action ran and made 260 API calls; memos with no `Answer:` line scored 0 without one. With the run's own rubric again, every `judge` action was a cache hit and made no API call.

Under the run's own rubric, every step's mean reward equals the reward the trainer logged for that step: the cache returned the same verdicts, and nothing was paid for.

![The rescore with the run's own rubric in the Union.ai console. Every judge action shows the cache-hit icon, and the run's 384 sub actions all succeeded, in 1 minute 36 seconds. The cache-hit icons and the succeeded count are outlined.](images/ui-rescore-cache-hits.png)

Rescoring with the run's own rubric: every `judge` action is a cache hit.

To train again under the new rubric instead, recover the finished run with the rubric as a changed input. `python ops.py fork <run-name>` calls `flyte.rerun(run_name, recover=True, rubric=RUBRIC_V2)`.

Recovery reuses an action when its name matches one that succeeded in the run, and an action's name folds in its inputs and its parent's name. `train` is the run's root, so its name is the same in the new run, and `trial` doesn't take the rubric. Step 1's trials, and the evaluation trials before training, keep their names and are reused, along with the three world builds. Judging runs again under the new rubric, the new rewards change the policy after step 1, and the later steps run their trials again. In an asynchronous run, the rubric is part of every policy version, step 1 and both evaluations included, so every trial runs again and only the world builds are reused. [`tests/test_fork_identity.py`](tests/test_fork_identity.py) checks that the trial names match. See [Recover a failed run](https://www.union.ai/docs/v2/union/user-guide/tasks/task-deployment/recover-runs/#changing-inputs).

**What happened:** we recovered the clean 20-step run with `RUBRIC_V2` and `steps=1`. One step is enough to show which actions a recovered run reuses. A full retrain would also run steps 2 onward again, because the policy differs from there.

The recovered run reused the world builds and 48 trials, step 1's and the before-training evaluation's, and ran only the after-training evaluation on the new weights. Judging reused the verdicts `rescore` had already cached and called the API only for the new ones. Step 1 took under a second, and its mean reward matched `rescore`'s for the same step. Most of the run's time was spent waiting for a GPU node.

## Fork a world, and fork a trial

### A world built once, forked per trial

Each world disk is built in one sandbox session and committed. Every trial then starts on a copy-on-write fork, with its writes kept private.

**What happened:** each world was built once, in seconds; later runs hit the cache. In the clean run, a trial's sandbox was ready about 1.2 s after it was submitted at the median: leasing a slot on a microVM node, forking the world disk copy-on-write, and booting. The slow tail, up to a minute, is sessions waiting for a free slot while two runs shared the pool and each held-out evaluation asked for all its sandboxes at once. A whole trial took about 40 s at the median.

### A trial forked mid-trajectory

`branch_trial` in [`branch.py`](branch.py) asks what would have happened if the agent had done something else at turn 3. It rebuilds the trial's sandbox as it was before that turn: a fresh fork of the world, then the trial's own tool calls up to that turn. Then it forks the running sandbox once per alternative with `sb.fork()`. Each copy continues differently and is scored by the verifier in that copy. The example's alternatives are scripted: the trial's own continuation, the reference memo, a memo from the wrong source, and giving up.

```bash
flyte run --copy-style all branch.py branch_trial --run_name <run-name> --trial_id s1-northwind-3-n0 --turn 3
```

Branch a training or smoke trial. The held-out evaluations before and after training share trial ids, and `branch_trial` refuses an id that names more than one finished trial.

The world has a stateful tool, working notes the agent appends to and reads back, so each fork carries live state from before the branch point.

**What happened:** we branched trial `s0-northwind-3-n0`, the East restated-margin task from a smoke run, at turn 3. `branch_trial` replayed the trial's first 3 tool calls on a fresh fork of the world, including its `add_note`, then forked that running sandbox once per alternative:

| Branch | Fork ready in | Verifier reward | Answer line |
| --- | --- | --- | --- |
| As recorded | 2.1 s | 1.0 | 36.1 |
| Reference memo | 2.5 s | 1.0 | 36.1 |
| Wrong source (the board deck's margin from before the restatement) | 2.7 s | 0.0 | 40.2 |
| Give up | 2.9 s | 0.0 | (none) |

Each branch's notes held the shared note from before the fork and only its own note after it.
