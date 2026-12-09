"""A whole Harbor trial on a laptop: the analyst agent (scripted policy, real tokenizer), the real tools
and the real verifier, with a local directory standing in for the Union sandbox.

`LocalDirEnvironment` maps the sandbox's absolute paths (/work, /tests, /logs, /opt/tools) into a temp
directory. It is a test double for `harbor_union.UnionSandboxEnvironment`, which runs the same calls
in a microVM.
"""

import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities

import worlds

PREFIXES = ("/work", "/tests", "/logs", "/opt/tools", "/installed-agent", "/solution")
ROOT = Path(os.environ.get("LOCAL_SANDBOX_ROOT", "/tmp/analyst-rl-local"))


def _map(text: str) -> str:
    for p in PREFIXES:
        text = text.replace(f"{p}", f"{ROOT}{p}") if f"{ROOT}{p}" not in text else text
    return text


class LocalDirEnvironment(BaseEnvironment):
    @staticmethod
    def type() -> str:
        return "local-dir"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(disable_internet=True)

    def _validate_definition(self):
        pass

    async def start(self, force_build: bool) -> None:
        await self.ensure_dirs(self._mount_targets(writable_only=True))

    async def stop(self, delete: bool):
        """Stops what this environment's commands left running (the tool server), and nothing else."""
        for group in self.__dict__.get("started", []):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGTERM)

    def get_tunnel_url(self, port: int) -> str:
        return f"http://127.0.0.1:{port}"

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None) -> ExecResult:
        e = {
            **os.environ,
            "WORLD_ROOT": f"{ROOT}/work/world",
            "OUTPUT_DIR": f"{ROOT}/work/output",
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            **(env or {}),
        }
        # In the sandbox a command starts under the task's workdir (/work); here, under its stand-in. Each
        # command gets its own process group, so `stop` can end what it left running in the background.
        with subprocess.Popen(
            ["bash", "-c", _map(command)],
            cwd=_map(cwd or self.task_env_config.workdir or "/work"),
            env=e,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as p:
            try:
                stdout, stderr = p.communicate(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                raise
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, 0)  # still has processes: remember it
            self.__dict__.setdefault("started", []).append(p.pid)
        return ExecResult(stdout=stdout, stderr=stderr, return_code=p.returncode)

    async def upload_file(self, source_path, target_path):
        t = Path(_map(target_path))
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_bytes(Path(source_path).read_bytes())
        if t.suffix in (".sh", ".py", ".md", ".json"):
            t.write_text(_map(t.read_text()))

    async def upload_dir(self, source_dir, target_dir):
        for p in Path(source_dir).rglob("*"):
            if p.is_file():
                await self.upload_file(p, f"{target_dir}/{p.relative_to(source_dir)}")

    async def download_file(self, source_path, target_path):
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(_map(source_path), target_path)

    async def download_dir(self, source_dir, target_dir):
        shutil.copytree(_map(source_dir), target_dir, dirs_exist_ok=True)


@pytest.fixture(scope="module")
def world():
    shutil.rmtree(ROOT, ignore_errors=True)
    (ROOT / "opt/tools").mkdir(parents=True)
    for f in ("worlds.py", "tools_server.py"):
        shutil.copy(HERE / f, ROOT / "opt/tools" / f)
    worlds.write_world_files("northwind", ROOT / "work/world")
    return ROOT


def run_trial(tmp_path, task, memo, transport="exec", **agent_kwargs):
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
    from harbor.trial.trial import Trial

    shutil.rmtree(ROOT / "work/output", ignore_errors=True)
    task_dir = worlds.write_task_dir(task, tmp_path / "tasks")
    config = TrialConfig(
        task=TaskConfig(path=task_dir),
        trial_name=f"{task.task_id}-local",
        trials_dir=tmp_path / "trials",
        agent=AgentConfig(
            import_path="analyst_agent:AnalystAgent",
            kwargs={"scripted": True, "scripted_memo": memo, "tool_transport": transport, **agent_kwargs},
        ),
        environment=EnvironmentConfig(import_path="test_trial_local:LocalDirEnvironment"),
    )

    async def go():
        return await (await Trial.create(config)).run()

    return asyncio.run(go())


def test_scripted_trials_score_and_keep_exact_tokens(world, tmp_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    task = worlds.tasks("northwind")[2]  # the restated-margin task

    good = run_trial(tmp_path, task, task.solution)
    assert good.exception_info is None, good.exception_info
    assert good.verifier_result.rewards["reward"] == 1.0
    meta = good.agent_result.metadata
    assert meta["stop_reason"] == "submit" and meta["turns"] == 5
    assert [c["name"] for c in meta["tool_calls"]] == ["list_files", "search_mail", "add_note", "write_file"]
    assert "Answer:" in meta["memo"]

    tokens, mask, lps = meta["tito_tokens"], meta["tito_loss_mask"], meta["tito_logprobs"]
    assert len(tokens) == len(mask) == len(lps)
    # The model's tokens are exactly what it generated, in order, and nothing else is trained on.
    generated = [t for t, m in zip(tokens, mask) if m == 1]
    turns = [m["content"] for m in meta["transcript"] if m["role"] == "assistant"]
    assert tok.decode(generated).replace("<|im_end|>", "").replace("\n", "") == "".join(turns).replace("\n", "")
    # The tool results are in the context the model saw, unmasked.
    text = tok.decode(tokens)
    assert "Restatement" in text and "<tool_response>" in text
    # Each observation starts right after the model's end-of-turn token and ends with the next turn's opening.
    assert text.count("<|im_start|>assistant") == 5

    bad = run_trial(tmp_path, task, None)
    assert bad.verifier_result.rewards["reward"] == 0.0
    assert bad.agent_result.metadata["memo"] == ""


def test_tools_over_mcp(world, tmp_path):
    task = worlds.tasks("northwind")[6]  # the approver task: needs the inbox
    result = run_trial(tmp_path, task, task.solution, transport="mcp")
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards["reward"] == 1.0
    tool_log = result.agent_result.metadata["tool_log"]
    assert "search_mail" in tool_log and "Restatement" in tool_log


def test_submitting_the_answer_as_an_argument_writes_a_scored_memo(world, tmp_path, monkeypatch):
    """The agent can answer through `submit(answer, memo)` alone: the tool writes the memo and its `Answer:` line."""
    import json

    import analyst_agent

    task = worlds.tasks("northwind")[2]
    body = task.solution.split("\n\nAnswer:")[0]

    def turns(memo):
        call = lambda name, **a: f"<tool_call>\n{json.dumps({'name': name, 'arguments': a})}\n</tool_call>"  # noqa: E731
        return [call("list_files"), call("submit", answer=task.answer, memo=body)]

    monkeypatch.setattr(analyst_agent, "scripted_turns", turns)
    result = run_trial(tmp_path, task, None)
    assert result.verifier_result.rewards["reward"] == 1.0
    meta = result.agent_result.metadata
    assert meta["stop_reason"] == "submit" and meta["memo"].endswith(f"Answer: {task.answer}\n")
    assert [c["name"] for c in meta["tool_calls"]] == ["list_files", "submit"]


def test_a_tool_result_that_overflows_the_context_is_not_kept(world, tmp_path, monkeypatch):
    """The trajectory SkyRL trains on never exceeds `max_context`: an observation that doesn't fit ends the
    trial at the context limit instead of being appended."""
    import json

    import analyst_agent

    task = worlds.tasks("northwind")[2]
    call = lambda name, **a: f"<tool_call>\n{json.dumps({'name': name, 'arguments': a})}\n</tool_call>"  # noqa: E731
    monkeypatch.setattr(analyst_agent, "scripted_turns", lambda memo: [call("search_mail", query="restatement")] * 3)

    full = run_trial(tmp_path, task, None).agent_result.metadata
    mask = full["tito_loss_mask"]
    prompt = mask.index(1)
    first_turn = prompt + mask[prompt:].index(0)  # the prompt and the model's first turn
    second = first_turn + mask[first_turn:].index(1)  # ... and the first tool result
    limit = second - 1  # room for the first turn, not for all of its tool result
    assert limit - prompt >= analyst_agent.MIN_TURN_TOKENS  # the first turn is sampled

    meta = run_trial(tmp_path, task, None, max_context=limit).agent_result.metadata
    assert meta["stop_reason"] == "context_limit"
    assert len(meta["tito_tokens"]) <= limit


def test_a_long_memo_reaches_the_judge_with_its_answer(world, tmp_path):
    """The judge reads the memo from the trial's record, and a memo without its `Answer:` line scores 0 there.
    A memo longer than any display limit must keep its end, where `submit` writes that line."""
    from judge import memo_has_answer

    task = worlds.tasks("northwind")[2]
    memo = "Working notes: " + "the restated figures agree with the inbox. " * 250 + "\n\n" + task.solution
    assert len(memo) > 10_000 and memo_has_answer(memo)

    result = run_trial(tmp_path, task, memo)
    assert result.verifier_result.rewards["reward"] == 1.0  # the verifier reads the whole file in the sandbox
    meta = result.agent_result.metadata
    assert meta["memo"] == memo
    assert memo_has_answer(meta["memo"])


def scripted(monkeypatch, *turns: list[tuple[str, dict]]):
    """Replaces the scripted policy with these turns, each a list of (tool, arguments) calls."""
    import json

    import analyst_agent

    def call(name, args):
        return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"

    monkeypatch.setattr(analyst_agent, "scripted_turns", lambda memo: ["\n".join(call(*c) for c in t) for t in turns])


def test_a_memo_written_in_the_same_turn_as_submit_is_kept(world, tmp_path, monkeypatch):
    """The turn's other calls run before `submit`: a `write_file` next to `submit()` is the memo submitted."""
    task = worlds.tasks("northwind")[2]
    scripted(monkeypatch, [("list_files", {})], [("write_file", {"path": worlds.MEMO_PATH, "text": task.solution}), ("submit", {})])
    result = run_trial(tmp_path, task, None)
    meta = result.agent_result.metadata
    assert meta["stop_reason"] == "submit"
    assert meta["memo"] == task.solution
    assert result.verifier_result.rewards["reward"] == 1.0


def test_a_submit_that_fails_does_not_end_the_trial(world, tmp_path, monkeypatch):
    """A `submit` the tool rejects (here, without its answer) comes back to the model as an error, like any
    other tool's, and the model can submit again."""
    task = worlds.tasks("northwind")[2]
    body = task.solution.split("\n\nAnswer:")[0]
    scripted(monkeypatch, [("submit", {"memo": body})], [("submit", {"answer": task.answer, "memo": body})])
    result = run_trial(tmp_path, task, None)
    meta = result.agent_result.metadata
    assert [c["name"] for c in meta["tool_calls"]] == ["submit", "submit"]
    assert "error" in meta["transcript"][2]["content"]
    assert meta["stop_reason"] == "submit" and meta["turns"] == 2
    assert result.verifier_result.rewards["reward"] == 1.0


def local_env(tmp_path) -> "LocalDirEnvironment":
    from harbor.models.task.config import EnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    return LocalDirEnvironment(
        environment_dir=tmp_path,
        environment_name="t",
        session_id="t__env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(),
    )


def test_stopping_the_local_sandbox_leaves_other_tool_servers_running(world, tmp_path):
    """The test double stops what it started, not every tool server on the machine."""
    import time

    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "tools_server.py", "serve"], start_new_session=True
    )
    try:
        env = local_env(tmp_path)
        asyncio.run(env.exec("(nohup sleep 60 > /dev/null 2>&1 &)"))
        group = env.started[0]
        asyncio.run(env.stop(delete=True))
        time.sleep(0.2)
        assert other.poll() is None, "another tool server was stopped"
        with pytest.raises(ProcessLookupError):
            os.killpg(group, 0)  # what this environment started is gone
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(other.pid, signal.SIGKILL)


def test_a_local_command_starts_where_the_sandboxs_would(world, tmp_path):
    result = asyncio.run(local_env(tmp_path).exec("pwd"))
    assert Path(result.stdout.strip()).resolve() == (ROOT / "work").resolve()
