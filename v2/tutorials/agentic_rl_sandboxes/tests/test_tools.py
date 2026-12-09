"""The analyst's tools on a real world's files: what `search` finds, and what it says when it finds nothing."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools_server
import worlds


@pytest.fixture(scope="module", params=worlds.WORLD_IDS)
def world(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    worlds.write_world_files(request.param, root)
    return root


@pytest.fixture
def tools(world, monkeypatch):
    monkeypatch.setattr(tools_server, "WORLD", world)
    return tools_server


def places(result: str) -> set[str]:
    return {line.split("]:")[0] + "]" for line in result.splitlines() if "]: ..." in line}


def test_search_matches_every_word_in_any_order(tools):
    # Neither phrase appears as written; every word of each appears in the report's results table.
    for query in ("East Q3 revenue", "Q3 revenue in the East region"):
        assert "reports/Q3-report.pdf [page 2]" in places(tools.search(query))


def test_a_phrase_still_matches(tools):
    assert "finance/budget-FY26.xlsx [sheet Plan]" in places(tools.search("plan revenue"))


def test_every_word_must_be_in_the_same_place(tools):
    result = tools.search("gross margin xylophone")
    assert result.startswith("no place contains every word")


def test_sheet_names_are_searchable(tools):
    assert "finance/budget-FY26.xlsx [sheet Opex]" in places(tools.search("opex"))


def test_the_operating_expense_question_finds_the_workbook(tools):
    found = places(tools.search("Q3 operating expense"))
    assert {"finance/budget-FY26.xlsx [sheet Opex]", "finance/budget-FY26.xlsx [sheet Summary]"} <= found


def test_no_match_lists_the_files_and_their_tools_and_nothing_else(tools, world):
    result = tools.search("quarterly bonus pool")
    lines = result.splitlines()
    assert (
        lines[0] == "no place contains every word of 'quarterly bonus pool'. The files, and the tool that opens each:"
    )
    files = sorted(str(p.relative_to(world)) for p in world.rglob("*") if p.is_file())
    assert lines[1:] == [f"  {f}  ({tools.OPENED_BY[Path(f).suffix]})" for f in files]
    assert not any(ch.isdigit() for ch in "".join(l.split("(")[1] for l in lines[1:]))  # tools only, no figures


def test_every_task_question_uses_words_the_files_use(world, tools):
    """Each content word of every question appears somewhere in the world's files, so search can find it."""
    world_id = world.name.rstrip("0123456789")
    files = [str(p.relative_to(world)) for p in world.rglob("*") if p.is_file()]
    text = " ".join(t for f in files for _, t in tools._texts(f)).lower()
    stop = set(
        "what was the in of a an to by how much did from as percent one decimal place which its give their name "
        "names who for using most recent figures across all lines negative if below differ region company-wide "
        "missed most dollars full approved".split()
    )
    for task in worlds.tasks(world_id):
        words = [w.strip("?,.()'").removesuffix("'s") for w in task.question.lower().split()]
        missing = {w for w in words if w and w not in stop and not w.startswith("$") and w not in text}
        assert not missing, f"{task.task_id}: {missing}"


# --- submit: the answer as an argument, the memo written with its `Answer:` line ---------------------------


@pytest.fixture
def output(tools, tmp_path, monkeypatch):
    monkeypatch.setattr(tools_server, "OUTPUT", tmp_path / "output")
    return tmp_path / "output" / "memo.md"


def verifier_reward(task, memo_path: Path, tmp_path: Path) -> float:
    import json
    import subprocess

    d = worlds.write_task_dir(task, tmp_path / "task")
    out = subprocess.run(
        [sys.executable, str(d / "tests/check.py"), str(d / "tests/expected.json"), str(memo_path)],
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)["reward"]


def test_submit_writes_the_memo_with_its_answer_line(tools, output):
    tools.submit("12.5", "Revenue was 12.5 per the report.")
    assert output.read_text() == "Revenue was 12.5 per the report.\n\nAnswer: 12.5\n"


def test_submit_replaces_an_answer_line_already_in_the_memo(tools, output):
    tools.submit("12.5", "Draft.\nAnswer: 9\nMore.")
    assert output.read_text() == "Draft.\nMore.\n\nAnswer: 12.5\n"


def test_submit_keeps_a_memo_written_earlier(tools, output):
    tools.write_file(str(output), "Written with write_file.\n\nAnswer: 3\n")
    tools.submit("", "")  # no answer, no memo: the file stays as it was
    assert output.read_text() == "Written with write_file.\n\nAnswer: 3\n"
    tools.submit("4", "")  # an answer and no memo: the earlier memo, with this answer
    assert output.read_text() == "Written with write_file.\n\nAnswer: 4\n"


def test_every_reference_answer_scores_through_submit(tools, output, world, tmp_path):
    world_id = world.name.rstrip("0123456789")
    for i, task in enumerate(worlds.tasks(world_id)):
        body = task.solution.split("\n\nAnswer:")[0]
        tools.submit(task.answer, body)
        assert verifier_reward(task, output, tmp_path / str(i)) == 1.0, task.task_id


# --- repeated calls ----------------------------------------------------------------------------------------


class CountingTools:
    def __init__(self):
        self.calls = []

    async def call(self, name, args):
        self.calls.append(name)
        return f"result {len(self.calls)} of {name}"


def agent_with(tools):
    import analyst_agent

    agent = analyst_agent.AnalystAgent.__new__(analyst_agent.AnalystAgent)
    agent.tools, agent.earlier_results = tools, {}
    return agent, analyst_agent.Trajectory()


def run_turn(agent, trajectory, *calls):
    import asyncio

    return asyncio.run(agent.call_tools([{"name": n, "arguments": a} for n, a in calls], 0, trajectory))


def test_a_repeated_call_returns_the_earlier_result_without_running_again():
    import analyst_agent

    tools = CountingTools()
    agent, trajectory = agent_with(tools)
    first = run_turn(agent, trajectory, ("search", {"query": "Q3 revenue"}))[0]
    again = run_turn(agent, trajectory, ("search", {"query": "Q3 revenue"}))[0]
    assert again == f"{analyst_agent.REPEATED_CALL}\n{first}"
    assert tools.calls == ["search"]
    run_turn(agent, trajectory, ("search", {"query": "Q3 plan"}))  # different arguments: a new call
    assert tools.calls == ["search", "search"]


def test_a_call_that_changes_the_sandbox_forgets_earlier_results():
    tools = CountingTools()
    agent, trajectory = agent_with(tools)
    run_turn(agent, trajectory, ("read_notes", {}))
    run_turn(agent, trajectory, ("add_note", {"text": "x"}))
    second = run_turn(agent, trajectory, ("read_notes", {}))[0]
    assert tools.calls == ["read_notes", "add_note", "read_notes"] and not second.startswith("You already")


# --- a dead tool server ------------------------------------------------------------------------------------


def test_a_dead_tool_server_is_an_infrastructure_failure():
    """When the sandbox dies, the MCP connection fails: the trial must be retried, not scored as the agent's error."""
    import asyncio

    import analyst_agent
    from records import InfrastructureError

    class DeadSession:
        async def call_tool(self, name, args):
            raise RuntimeError("Connection closed")  # what mcp raises when the tunnel's far end is gone

    class AnswersWithAnError:
        async def call_tool(self, name, args):
            return type("Result", (), {"content": [type("Text", (), {"text": "error: no such file"})()]})()

    tools = analyst_agent.MCPTools.__new__(analyst_agent.MCPTools)
    tools.session = DeadSession()
    with pytest.raises(InfrastructureError, match="tool server unreachable"):
        asyncio.run(tools.call("read_pdf", {"path": "x.pdf"}))
    tools.session = AnswersWithAnError()  # a tool's own error is a result the model sees
    assert asyncio.run(tools.call("read_pdf", {"path": "x.pdf"})) == "error: no such file"


# --- failures before and around the agent ------------------------------------------------------------------


def test_the_router_wait_ends_before_the_agent_timeout():
    """A router that stays down must end the trial as an infrastructure failure (retried), not run into the
    agent's timeout (recorded as a timeout): the wait stops at the trial's deadline, whatever `wait_s` is."""
    import asyncio
    import time

    import analyst_agent

    async def resolve():
        return "http://127.0.0.1:9"  # nothing listens here

    sampler = analyst_agent.RouterSampler(resolve, "policy", "s", seed=0, wait_s=900, deadline=time.monotonic() + 0.5)
    t0 = time.monotonic()
    with pytest.raises(ConnectionError):
        asyncio.run(sampler.sample([1, 2], 8))
    assert time.monotonic() - t0 < 5
    assert analyst_agent.ROUTER_DEADLINE_S < worlds.AGENT_TIMEOUT_S
    assert f"timeout_sec = {worlds.AGENT_TIMEOUT_S}" in worlds.TASK_TOML.format(world_id="w", kind="k")


def test_a_tool_server_that_does_not_start_is_an_infrastructure_failure():
    import asyncio
    from types import SimpleNamespace

    import analyst_agent
    from records import InfrastructureError

    class Env:
        async def exec(self, cmd, **kwargs):
            failed = "create_connection" in cmd
            return SimpleNamespace(return_code=1 if failed else 0, stdout="Traceback: port in use", stderr="")

    with pytest.raises(InfrastructureError, match="tool server did not start"):
        asyncio.run(analyst_agent.MCPTools(Env()).start())


def test_an_mcp_connection_that_fails_is_an_infrastructure_failure_and_closes_what_opened(monkeypatch):
    import asyncio
    import contextlib
    from types import SimpleNamespace

    import analyst_agent
    from records import InfrastructureError

    closed = []

    @contextlib.asynccontextmanager
    async def http_client(url):
        try:
            yield "read", "write"
        finally:
            closed.append(url)

    class FailingSession:
        def __init__(self, read, write):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def initialize(self):
            raise OSError("connection reset")

    class Env:
        async def exec(self, cmd, **kwargs):
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        def get_tunnel_url(self, port):
            return "http://sandbox"

    monkeypatch.setattr(analyst_agent, "http_client", http_client)
    monkeypatch.setattr(analyst_agent, "ClientSession", FailingSession)
    with pytest.raises(InfrastructureError, match="connection reset"):
        asyncio.run(analyst_agent.MCPTools(Env()).start())
    assert closed == ["http://sandbox/mcp"]


def test_looking_up_and_connecting_to_the_router_stop_at_the_trial_deadline():
    """A router address that never answers (a trainer pod that's gone) must not hold a connection attempt past
    the deadline: the lookup and the TCP connect are bounded by it. Reading a response is not: a slow
    generation from a healthy router is the policy's time, not an infrastructure failure."""
    import asyncio
    import time

    import httpx

    import analyst_agent

    async def hangs():
        await asyncio.sleep(3600)

    sampler = analyst_agent.RouterSampler(hangs, "policy", "s", seed=0, deadline=time.monotonic() + 0.5)
    t0 = time.monotonic()
    with pytest.raises(ConnectionError):
        asyncio.run(asyncio.wait_for(sampler.sample([1, 2], 8), 5))  # a TimeoutError here: the lookup hung
    assert time.monotonic() - t0 < 5

    timeouts = []

    def handler(request):
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, json={"choices": [{"token_ids": [3], "logprobs": {"token_logprobs": [-0.1]}}]})

    async def resolve():
        return "http://router"

    sampler = analyst_agent.RouterSampler(resolve, "policy", "s", seed=0, deadline=time.monotonic() + 20)
    sampler.client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=300)
    assert asyncio.run(sampler.sample([1, 2], 8))[0] == [3]
    assert timeouts[0]["connect"] <= 20 and timeouts[0]["read"] == 300


# --- the verifier: a name answer names one candidate ------------------------------------------------------


@pytest.mark.parametrize(
    "line, reward",
    [
        ("{answer}", 1.0),
        ("the {answer} region", 1.0),
        ("{answer} (it missed its plan by the most)", 1.0),
        ("{lower}", 1.0),
        ("North South East West Central", 0.0),  # every region: not an answer
        ("{answer} or {other}", 0.0),
        ("{other}", 0.0),
        ("{answer}ern", 0.0),  # a word that only contains the name
        ("", 0.0),
    ],
)
def test_a_region_answer_must_name_one_region(tmp_path, line, reward):
    task = next(t for t in worlds.tasks("northwind") if t.task_id == "northwind-6")
    other = next(g for g in worlds.REGIONS if g != task.answer)
    memo = tmp_path / "memo.md"
    memo.write_text("Memo.\n\nAnswer: " + line.format(answer=task.answer, lower=task.answer.lower(), other=other) + "\n")
    assert verifier_reward(task, memo, tmp_path) == reward


@pytest.mark.parametrize(
    "line, reward",
    [("{answer}", 1.0), ("{answer}, the CFO", 1.0), ("{answer} or {other}", 0.0), ("{other}", 0.0)],
)
def test_a_person_answer_must_name_one_person(tmp_path, line, reward):
    task = next(t for t in worlds.tasks("northwind") if t.task_id == "northwind-7")
    other = next(p for p in worlds.PEOPLE if p != task.answer)
    memo = tmp_path / "memo.md"
    memo.write_text("Memo.\n\nAnswer: " + line.format(answer=task.answer, other=other) + "\n")
    assert verifier_reward(task, memo, tmp_path) == reward


def test_every_reference_memo_still_passes_the_verifier(tmp_path):
    for task in [t for w in worlds.WORLD_IDS for t in worlds.tasks(w)]:
        memo = tmp_path / f"{task.task_id}.md"
        memo.write_text(task.solution)
        assert verifier_reward(task, memo, tmp_path / task.task_id) == 1.0, task.task_id
