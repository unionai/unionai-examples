"""The held-out eval before training (SkyRL's engines) and after it (the final checkpoint on a standalone
vLLM) must sample the same way, or the comparison means nothing. Everything that decides sampling is on
the client side and shared: the trials and their seeds, the request's sampling parameters, the chat
template and the turn limit. The server is only told not to add defaults of its own.
"""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyst_agent
import records
import train as T


def test_before_and_after_run_the_same_trials_with_the_same_seeds():
    before = T.eval_specs("v0", run_seed=0, samples=4)
    after = T.eval_specs("final-abc", run_seed=0, samples=4)
    key = lambda s: (s.task_id, s.sample_index, s.seed, s.step)  # noqa: E731
    assert [key(s) for s in before] == [key(s) for s in after]
    assert len(before) == 8 * 4 and {s.policy_version for s in before} != {s.policy_version for s in after}


def test_every_request_carries_the_shared_sampling_parameters():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"token_ids": [1, 2], "logprobs": {"token_logprobs": [-0.1, -0.2]}, "finish_reason": "stop"}
                ]
            },
        )

    async def go():
        async def url():
            return "http://router"

        sampler = analyst_agent.RouterSampler(url, "policy", session_id="t", seed=7)
        sampler.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await sampler.sample([1, 2, 3], 64)
        await sampler.sample([1, 2, 3, 4], 64)

    asyncio.run(go())
    for i, b in enumerate(bodies):
        assert {k: b[k] for k in records.SAMPLING} == records.SAMPLING
        assert b["seed"] == 7 + i and b["max_tokens"] == 64


def test_the_standalone_server_adds_no_sampling_defaults(monkeypatch):
    seen = {}

    class FakePopen:
        def __init__(self, cmd):
            seen["cmd"] = cmd

        def poll(self):
            return 1  # exits at once: enough to see the command

        def terminate(self):
            pass

        def wait(self, timeout=None):
            pass

    monkeypatch.setattr("subprocess.Popen", FakePopen)

    async def go():
        async with T.serve_weights("/weights", T.MODEL):
            pass

    with pytest.raises(RuntimeError):
        asyncio.run(go())
    cmd = seen["cmd"]
    assert cmd[cmd.index("--generation-config") + 1] == "vllm"
    assert cmd[cmd.index("--served-model-name") + 1] == "policy"


def test_serve_weights_raises_when_vllm_never_becomes_healthy(monkeypatch):
    class AliveButNeverHealthy:
        def __init__(self, cmd):
            pass

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            pass

    async def refuse(self, url, **kwargs):
        raise httpx.ConnectError("refused")

    async def no_wait(seconds):
        pass

    monkeypatch.setattr("subprocess.Popen", AliveButNeverHealthy)
    monkeypatch.setattr(httpx.AsyncClient, "get", refuse)
    monkeypatch.setattr(T.asyncio, "sleep", no_wait)
    entered = []

    async def go():
        async with T.serve_weights("/weights", T.MODEL) as url:
            entered.append(url)

    with pytest.raises(RuntimeError, match="healthy"):
        asyncio.run(go())
    assert entered == []
