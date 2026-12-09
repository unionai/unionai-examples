"""The analyst agent: a Harbor agent that runs in the trial's pod and works in the sandbox through tools.

Each turn, the model (served by SkyRL's vLLM engines) writes either a tool call or a final answer.
Tool calls run in the sandbox, against the world's files, and their output goes back to the model.
The attempt ends when the model calls `submit`, answers without a tool call, or runs out of turns.

Training needs exactly the tokens the model saw and produced, so this agent works in token ids end to
end ("token in, token out", or TITO). It never re-tokenizes text it already has:

- the conversation is one growing list of token ids;
- tokens the model generated get loss mask 1 and the log-probabilities vLLM returned;
- tool results and chat-template glue get loss mask 0.

The result is stored in Harbor's `AgentContext.metadata` under `tito_tokens`, `tito_loss_mask` and
`tito_logprobs`, where the trial task reads it (trial.trial_record).

The policy is pluggable. `RouterSampler` calls SkyRL's router; `ScriptedSampler` replays a fixed plan
so the whole pipeline (sandboxes, tools, verifier, judge, retries) can be tested without a GPU.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import json
import re
import shlex
import time
from typing import Any, Protocol

import flyte.storage
import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from mcp import ClientSession
from transformers import AutoTokenizer

import tools_server
from records import SAMPLING, InfrastructureError
from worlds import AGENT_TIMEOUT_S, MEMO_PATH, TOOLS_DIR

try:  # mcp 2.x, which Harbor requires
    from mcp.client.streamable_http import streamable_http_client as http_client
except ImportError:  # mcp 1.x
    from mcp.client.streamable_http import streamablehttp_client as http_client

TOOLS_PORT = 8000  # where the tool server listens in the sandbox

# How much of each thing is kept. The model's context is small, and the judge reads the tool log.
REPEATED_CALL = "You already made this call; the result is the same."
SUBMITTED = "submitted:"  # how a successful `submit` result starts (tools_server.submit)
CHANGES_STATE = {"write_file", "add_note", "submit"}  # tools whose calls invalidate earlier results
THINKING = re.compile(r"<think>.*?</think>", re.S)

# How long into a trial the agent may still wait for the router: short of Harbor's agent timeout, so a router
# that stays down ends the trial as an infrastructure failure (retried) rather than a timeout (scored).
ROUTER_DEADLINE_S = AGENT_TIMEOUT_S - 60
MIN_TURN_TOKENS = 64  # stop when less room than this is left in the context for the next turn
MAX_RESULT_CHARS = 6000  # of a tool's output, in the model's context (the end of it)
TRANSCRIPT_RESULT_CHARS = 2000  # of a tool's output, in the transcript
LOG_ARGS_CHARS = 200  # of a tool call's arguments, in the tool log
LOG_RESULT_CHARS = 300  # of a tool's output, in the tool log
TOOL_LOG_CHARS = 12000  # of the tool log (the end of it)


SYSTEM = (
    "You are a careful financial analyst. Answer from the company's files, not from memory. "
    "Check whether later emails correct figures in reports or decks. Use one tool call per turn."
)


# --- tool schemas, generated from the tool functions themselves ----------------------------------------


def tool_schemas() -> list[dict]:
    schemas = []
    for fn in tools_server.TOOLS:
        params = {}
        required = []
        for p in inspect.signature(fn).parameters.values():
            params[p.name] = {"type": "string"}
            if p.default is inspect.Parameter.empty:
                required.append(p.name)
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": fn.__name__,
                    "description": (fn.__doc__ or "").strip(),
                    "parameters": {"type": "object", "properties": params, "required": required},
                },
            }
        )
    return schemas


# --- policies --------------------------------------------------------------------------------------------


class Sampler(Protocol):
    async def sample(self, prompt_ids: list[int], max_tokens: int) -> tuple[list[int], list[float], str]:
        """Returns (generated token ids, their log-probabilities, finish reason: "stop" or "length")."""


class RouterSampler:
    """Samples from SkyRL's inference router with token ids in and token ids out (vLLM's /v1/completions).

    The router's address is looked up, not fixed: when the training task is retried, its router comes
    back at a new address. On a connection error the sampler looks the address up again and backs off,
    for up to `wait_s`, which covers a trainer reloading its model, but never past `deadline` (a
    `time.monotonic()` value): the trial's own time limit.
    """

    def __init__(
        self, resolve_url, model: str, session_id: str, seed: int, wait_s: float = 900, deadline: float | None = None
    ):
        self.resolve_url = resolve_url
        self.model = model
        self.seed = seed
        self.turn = 0
        self.wait_s = wait_s
        self.deadline = deadline
        # Pins all turns of one trial to one engine, so its prefix cache is reused.
        self.client = httpx.AsyncClient(timeout=300, headers={"X-Session-ID": session_id})
        self.url: str | None = None

    async def sample(self, prompt_ids, max_tokens):
        body = {
            "model": self.model,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            **SAMPLING,
            "logprobs": 0,  # the sampled token's log-probability only, no alternatives
            "return_token_ids": True,
            "skip_special_tokens": False,
            "include_stop_str_in_output": True,
            "seed": self.seed + self.turn,  # a regenerated trial samples the same way, turn for turn
        }
        self.turn += 1
        deadline, delay = time.monotonic() + self.wait_s, 2.0
        if self.deadline is not None:
            deadline = min(deadline, self.deadline)
        while True:
            # The lookup and the TCP connect stop at the deadline: an address that never answers (a trainer
            # pod that's gone) is an infrastructure failure. Reading the response doesn't: a slow generation
            # from a healthy router is the policy's time, and a trial that runs out of it is a timeout.
            left = max(0.1, deadline - time.monotonic())
            try:
                if not self.url:
                    self.url = (await asyncio.wait_for(self.resolve_url(), left)).rstrip("/")
                timeout = httpx.Timeout(self.client.timeout.read, connect=min(left, 30.0))
                r = await self.client.post(f"{self.url}/v1/completions", json=body, timeout=timeout)
                r.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError, asyncio.TimeoutError) as e:
                if isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500:
                    raise
                if time.monotonic() > deadline:
                    raise ConnectionError(f"router unreachable until the trial's deadline: {e}") from e
                self.url = None  # look the address up again: the trainer may have restarted
                await asyncio.sleep(max(0.0, min(delay, deadline - time.monotonic())))
                delay = min(delay * 2, 30)
        choice = r.json()["choices"][0]
        ids = choice["token_ids"]
        logprobs = [lp if lp is not None else 0.0 for lp in choice["logprobs"]["token_logprobs"]]
        return ids, logprobs, "length" if choice.get("finish_reason") == "length" else "stop"


class ScriptedSampler:
    """Plays a fixed list of assistant turns. With the task's reference memo it scores 1, without it 0:
    enough to check every part of the pipeline before spending GPU time."""

    def __init__(self, tokenizer, turns: list[str]):
        self.tok = tokenizer
        self.turns = list(turns)

    async def sample(self, prompt_ids, max_tokens):
        text = (self.turns.pop(0) if self.turns else "I'm done.") + end_of_turn(self.tok)
        ids = self.tok.encode(text, add_special_tokens=False)
        return ids, [0.0] * len(ids), "stop"


def scripted_turns(memo: str | None) -> list[str]:
    def call(name: str, **args: str) -> str:
        return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"

    turns = [
        call("list_files"),
        call("search_mail", query="restatement"),
        call("add_note", text="Checked the inbox for restatements before using report figures."),
    ]
    if memo is not None:
        turns.append(call("write_file", path=MEMO_PATH, text=memo))
    return turns + [call("submit")]


# --- tools -----------------------------------------------------------------------------------------------


class ExecTools:
    """Runs each tool call as a command in the sandbox: no server, one process per call. Trials use MCPTools;
    the laptop tests use this, against a local directory with no port to reach."""

    def __init__(self, env: BaseEnvironment):
        self.env = env

    async def call(self, name: str, args: dict) -> str:
        cmd = f"cd {TOOLS_DIR} && python3 tools_server.py call {shlex.quote(name)} {shlex.quote(json.dumps(args))}"
        r = await self.env.exec(cmd, timeout_sec=60)
        return (r.stdout or "") + (f"\n[exit {r.return_code}] {r.stderr}" if r.return_code else "")

    async def aclose(self):
        pass


class MCPTools:
    """Calls the world's MCP server, started in the sandbox and reached through its port URL."""

    def __init__(self, env: BaseEnvironment):
        self.env = env
        self.stack = contextlib.AsyncExitStack()
        self.session = None  # the MCP client session, once started

    async def start(self):
        await self.env.exec(
            f"cd {TOOLS_DIR} && (nohup python3 tools_server.py serve --port {TOOLS_PORT} > /tmp/tools.log 2>&1 &)"
        )
        ready = await self.env.exec(
            'python3 -c "import socket,time\n'
            "for _ in range(100):\n"
            f"    try: socket.create_connection(('127.0.0.1',{TOOLS_PORT}),1); break\n"
            "    except OSError: time.sleep(0.1)\n"
            "else: raise SystemExit('tool server did not start')\""
        )
        # The agent hasn't run yet: a tool server that doesn't start is the sandbox's failure, retried, not scored.
        if ready.return_code:
            log = await self.env.exec("cat /tmp/tools.log")
            raise InfrastructureError(f"tool server did not start: {log.stdout}")
        url = self.env.get_tunnel_url(TOOLS_PORT) + "/mcp"
        try:
            read, write, *_ = await self.stack.enter_async_context(http_client(url))
            self.session = await self.stack.enter_async_context(ClientSession(read, write))
            await self.session.initialize()
        except Exception as e:
            await self.stack.aclose()  # whatever opened before the failure
            raise InfrastructureError(f"tool server unreachable: {type(e).__name__}: {e}") from e

    async def call(self, name: str, args: dict) -> str:
        """A tool's errors come back as its result. An error from the MCP connection itself means the tool
        server is gone (the sandbox died): an infrastructure failure, so the trial is retried, not scored."""
        try:
            res = await self.session.call_tool(name, args)
        except Exception as e:
            raise InfrastructureError(f"tool server unreachable: {type(e).__name__}: {e}") from e
        return "\n".join(getattr(c, "text", "") for c in res.content)

    async def aclose(self):
        await self.stack.aclose()


# --- the agent -------------------------------------------------------------------------------------------


class AnalystAgent(BaseAgent):
    """A Harbor agent that runs outside the sandbox: in the trial's pod, working in the sandbox through tools."""

    def __init__(
        self,
        *args,
        model_path: str = "Qwen/Qwen3-4B",
        router_ref: str = "",
        seed: int = 0,
        served_model_name: str = "policy",
        scripted_memo: str | None = None,
        scripted: bool = False,
        tool_transport: str = "mcp",
        max_turns: int = 12,
        max_tokens_per_turn: int = 2048,
        thinking: bool = True,
        max_context: int = 16384,
        kill_sandbox_at_turn: int = -1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.model_path = model_path
        self.router_ref = router_ref
        self.served_model_name = served_model_name
        self.seed = seed
        self.scripted = scripted
        self.scripted_memo = scripted_memo
        self.tool_transport = tool_transport
        self.max_turns = max_turns
        self.max_tokens_per_turn = max_tokens_per_turn
        self.thinking = thinking  # Qwen3's thinking mode: a <think> block before each answer
        self.max_context = max_context
        self.kill_sandbox_at_turn = kill_sandbox_at_turn  # failure injection: see trial.harbor_trial_config
        self.tools = None
        self.earlier_results: dict[tuple[str, str], str] = {}  # (tool, arguments) -> result, this trial

    @staticmethod
    def name() -> str:
        return "union-analyst"

    def version(self) -> str:
        return "1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        if self.tool_transport == "mcp":
            self.tools = MCPTools(environment)
            await self.tools.start()
        else:
            self.tools = ExecTools(environment)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        tok = load_tokenizer(self.model_path)
        sampler = self.sampler(tok, environment)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]
        trajectory = Trajectory()
        prompt = render(tok, messages, tools=tool_schemas(), add_generation_prompt=True, thinking=self.thinking)
        trajectory.add_context(prompt)
        trajectory.transcript.append({"role": "user", "content": instruction})
        stop, t_llm, t_env = "turn_limit", 0.0, 0.0
        memo = ""
        try:
            for turn in range(self.max_turns):
                if turn == self.kill_sandbox_at_turn:
                    await kill_sandbox(environment)
                budget = min(self.max_tokens_per_turn, self.max_context - len(trajectory.tokens))
                if budget < MIN_TURN_TOKENS:
                    stop = "context_limit"
                    break
                t0 = time.monotonic()
                ids, logprobs, finish = await sampler.sample(trajectory.tokens, budget)
                t_llm += time.monotonic() - t0
                trajectory.add_generated(ids, logprobs)
                text = tok.decode(ids, skip_special_tokens=False).replace(end_of_turn(tok), "")
                text = THINKING.sub("", text).strip()  # tool calls count only outside the thinking
                trajectory.transcript.append({"role": "assistant", "content": text})
                if finish == "length":
                    stop = "generation_limit"
                    break
                calls = parse_tool_calls(text)
                if not calls:
                    stop = "final"
                    break
                # The turn's other calls run first, so a memo written next to `submit` is the one submitted. Then
                # the first submit: submit(answer, memo) saves the memo; submit() keeps what's there, and isn't run.
                submits = [c for c in calls if c["name"] == "submit"]
                ordered = [c for c in calls if c["name"] != "submit"] + [s for s in submits[:1] if s["arguments"]]
                t0 = time.monotonic()
                results = await self.call_tools(ordered, turn, trajectory)
                t_env += time.monotonic() - t0
                # A submit the tool rejected comes back to the model as an error, like any other tool's.
                if submits and (not submits[0]["arguments"] or results[-1].startswith(SUBMITTED)):
                    stop = "submit"
                    break
                ends_with_eos = bool(ids) and ids[-1] == tok.eos_token_id
                observation = observation_tokens(tok, results, ends_with_eos, self.thinking)
                if len(trajectory.tokens) + len(observation) > self.max_context:  # never train past the context
                    stop = "context_limit"
                    break
                trajectory.add_context(observation)
            memo = (await environment.exec(f"cat {MEMO_PATH} 2>/dev/null || true")).stdout or ""
        finally:
            if self.tools is not None:
                await self.tools.aclose()
        # The whole memo: the judge reads it, and `submit` writes its `Answer:` line at the end.
        context.metadata = trajectory.metadata(stop, memo, t_llm, t_env, sandbox_startup(environment))
        context.n_output_tokens = sum(trajectory.loss_mask)
        context.n_input_tokens = len(trajectory.tokens) - sum(trajectory.loss_mask)

    def sampler(self, tok, environment: BaseEnvironment) -> Sampler:
        """The policy: SkyRL's router, or a scripted plan for runs without a GPU."""
        if self.scripted:
            return ScriptedSampler(tok, scripted_turns(self.scripted_memo))
        return RouterSampler(
            lambda: read_router_url(self.router_ref),
            self.served_model_name,
            session_id=environment.session_id,
            seed=self.seed,
            deadline=time.monotonic() + ROUTER_DEADLINE_S,  # called as the agent starts: Harbor's clock with it
        )

    async def call_tools(self, calls: list[dict], turn: int, trajectory: Trajectory) -> list[str]:
        """Runs one turn's tool calls in the sandbox, records them, and returns what the model sees of each.

        A call identical to one already made in this trial (same tool, same arguments) isn't run again: the model
        gets the earlier result, after one line saying so. A call that changes the sandbox (writing a file or a
        note, submitting) forgets the earlier results, since they may no longer hold."""
        results = []
        for c in calls:
            key = (c["name"], json.dumps(c["arguments"], sort_keys=True))
            if c["name"] == "_parse_error":  # a malformed call: the model sees the parse error as the result
                out = c["arguments"]["error"]
            elif key in self.earlier_results:
                out = f"{REPEATED_CALL}\n{self.earlier_results[key]}"
            else:
                out = await self.tools.call(c["name"], c["arguments"])
                if c["name"] in CHANGES_STATE:
                    self.earlier_results.clear()
                else:
                    self.earlier_results[key] = out
            results.append(out[-MAX_RESULT_CHARS:])
            trajectory.transcript.append({"role": "tool", "name": c["name"], "content": out[:TRANSCRIPT_RESULT_CHARS]})
            trajectory.tool_calls.append({"turn": turn, "name": c["name"], "arguments": c["arguments"]})
            args = json.dumps(c["arguments"])[:LOG_ARGS_CHARS]
            trajectory.tool_log.append(f"{c['name']}({args}) -> {out[:LOG_RESULT_CHARS]!r}")
        return results


@dataclasses.dataclass
class Trajectory:
    """A trial's conversation: as token ids with a loss mask (what training needs) and as text (what the
    judge and people read)."""

    tokens: list[int] = dataclasses.field(default_factory=list)
    loss_mask: list[int] = dataclasses.field(default_factory=list)  # 1 for tokens the model generated
    logprobs: list[float] = dataclasses.field(default_factory=list)
    transcript: list[dict] = dataclasses.field(default_factory=list)
    tool_log: list[str] = dataclasses.field(default_factory=list)  # one line per tool call, for the judge
    tool_calls: list[dict] = dataclasses.field(default_factory=list)  # structured, so a branch can replay them

    def add_generated(self, ids: list[int], logprobs: list[float]) -> None:
        """Tokens the model generated: trained on."""
        self.tokens += ids
        self.loss_mask += [1] * len(ids)
        self.logprobs += logprobs

    def add_context(self, ids: list[int]) -> None:
        """Tokens the model was given (the prompt, tool results, chat-template glue): not trained on."""
        self.tokens += ids
        self.loss_mask += [0] * len(ids)
        self.logprobs += [0.0] * len(ids)

    def metadata(self, stop: str, memo: str, t_llm: float, t_env: float, startup: dict) -> dict:
        """What the agent hands back to Harbor in `AgentContext.metadata`."""
        return {
            "tito_tokens": self.tokens,
            "tito_loss_mask": self.loss_mask,
            "tito_logprobs": self.logprobs,
            "stop_reason": stop,
            "transcript": self.transcript,
            "memo": memo,
            "tool_log": "\n".join(self.tool_log)[-TOOL_LOG_CHARS:],
            "tool_calls": self.tool_calls,
            "turns": sum(1 for m in self.transcript if m["role"] == "assistant"),
            "time_llm_s": round(t_llm, 2),
            "time_env_s": round(t_env, 2),
            # How long the sandbox took to be ready, as the sandbox SDK measured it (Union sandboxes only):
            # submit (enqueue), ready (until a node reported its address: lease, fork, boot), connect.
            "sandbox_startup": startup,
        }


async def kill_sandbox(environment: BaseEnvironment) -> None:
    """Failure injection: loses the VM mid-trajectory. The next command fails with InfrastructureError and the
    trial is retried from the start. Union sandboxes only; other environments are left alone."""
    session = getattr(environment, "session", None)
    if session is not None:
        await session.cancel("failure injection: sandbox killed mid-trajectory")


async def read_router_url(ref: str) -> str:
    """The router's current address. `ref` is a JSON file the training task rewrites on every attempt
    (or a plain http URL, for a router that doesn't move)."""
    if ref.startswith("http"):
        return ref
    chunks = [c async for c in flyte.storage.get_stream(ref)]
    return json.loads(b"".join(chunks))["url"]


def sandbox_startup(environment) -> dict:
    """The sandbox's start timings, from the sandbox SDK. Empty for environments that aren't Union sandboxes."""
    st = getattr(getattr(environment, "session", None), "startup", None)
    if st is None:
        return {}
    return {
        "submit": round(st.submit, 3),
        "ready": round(st.ready, 3),
        "connect": round(st.connect, 3),
        "total": round(st.total, 3),
    }


# --- token helpers ---------------------------------------------------------------------------------------

TOKENIZERS: dict[str, Any] = {}  # loaded once per process


def load_tokenizer(model_path: str):
    if model_path not in TOKENIZERS:
        TOKENIZERS[model_path] = AutoTokenizer.from_pretrained(model_path)
    return TOKENIZERS[model_path]


def end_of_turn(tok) -> str:
    """The token that ends an assistant turn: the tokenizer's end-of-sequence token (Qwen3: `<|im_end|>`)."""
    return tok.decode([tok.eos_token_id])


def render(tok, messages, add_generation_prompt=False, tools=None, tokenize=True, thinking=False):
    """The chat template applied to `messages`, as token ids (or text). Rendered to text and then encoded,
    so the result is a plain list of ids whatever the tokenizer's version returns."""
    text = tok.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        tokenize=False,
        enable_thinking=thinking,  # off: Qwen3's template opens each assistant turn with an empty <think> block
    )
    return tok.encode(text, add_special_tokens=False) if tokenize else text


def observation_tokens(tok, results: list[str], ends_with_eos: bool, thinking: bool = False) -> list[int]:
    """The tokens that follow an assistant turn: the tool results, then the next turn's opening.

    Rendered by the chat template after a fixed stand-in assistant turn and cut right after that turn's
    end-of-turn token, so the model's own tokens are never re-rendered. (A chat template may render a
    past assistant turn differently from the one it is completing: Qwen3's drops the empty reasoning
    block from earlier turns.)
    """
    marker = "@@assistant-turn@@"
    eos = end_of_turn(tok)
    base = [{"role": "user", "content": "x"}, {"role": "assistant", "content": marker}]
    full = render(
        tok,
        base + [{"role": "tool", "content": r} for r in results],
        add_generation_prompt=True,
        tokenize=False,
        thinking=thinking,
    )
    cut = full.index(marker + eos) + len(marker + eos)
    glue = ("" if ends_with_eos else eos) + full[cut:]
    return tok.encode(glue, add_special_tokens=False)


TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_tool_calls(text: str) -> list[dict]:
    """Qwen-style `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` blocks. A malformed call becomes
    an error the model sees as the tool's result, so it can fix it."""
    calls = []
    for raw in TOOL_CALL.findall(text):
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise TypeError(f"expected an object, got {type(obj).__name__}")
            args = obj.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise TypeError(f"expected `arguments` to be an object, got {type(args).__name__}")
            calls.append({"name": str(obj["name"]), "arguments": {k: str(v) for k, v in args.items()}})
        except (ValueError, KeyError, TypeError) as e:
            calls.append({"name": "_parse_error", "arguments": {"error": f"error: could not parse tool call: {e}"}})
    return calls
