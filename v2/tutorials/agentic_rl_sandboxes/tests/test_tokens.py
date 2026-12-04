"""The agent derives the end-of-turn token from the tokenizer instead of naming Qwen3's. For Qwen3 that must
give exactly the token ids the literal `<|im_end|>` gave: training data depends on them."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyst_agent


@pytest.fixture(scope="module")
def tok():
    return analyst_agent.load_tokenizer("Qwen/Qwen3-4B")


def test_qwen3_end_of_turn_is_im_end(tok):
    assert analyst_agent.end_of_turn(tok) == "<|im_end|>"
    assert tok.encode(analyst_agent.end_of_turn(tok), add_special_tokens=False) == [tok.eos_token_id] == [151645]


def test_scripted_turns_encode_as_with_the_literal_token(tok):
    turns = analyst_agent.scripted_turns("Revenue rose.\n\nAnswer: 12.5\n")
    sampler = analyst_agent.ScriptedSampler(tok, turns)
    for turn in turns:
        ids, _, _ = asyncio.run(sampler.sample([], 64))
        assert ids == tok.encode(turn + "<|im_end|>", add_special_tokens=False)


def test_observation_starts_with_end_of_turn_only_when_the_model_did_not_emit_it(tok):
    with_eos = analyst_agent.observation_tokens(tok, ["result"], ends_with_eos=True)
    without_eos = analyst_agent.observation_tokens(tok, ["result"], ends_with_eos=False)
    assert without_eos == [tok.eos_token_id] + with_eos
    assert tok.decode(with_eos).startswith("\n<|im_start|>user\n<tool_response>")


# --- thinking mode -----------------------------------------------------------------------------------------


def test_with_thinking_the_next_turn_opens_without_an_empty_think_block(tok):
    on = tok.decode(analyst_agent.observation_tokens(tok, ["r"], ends_with_eos=True, thinking=True))
    off = tok.decode(analyst_agent.observation_tokens(tok, ["r"], ends_with_eos=True, thinking=False))
    assert on.endswith("<|im_start|>assistant\n")
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prompt = [{"role": "user", "content": "q"}]
    assert tok.decode(analyst_agent.render(tok, prompt, add_generation_prompt=True, thinking=True)).endswith(
        "<|im_start|>assistant\n"
    )


def test_tool_calls_inside_the_thinking_dont_count():
    text = '<think>maybe <tool_call>\n{"name": "list_files", "arguments": {}}\n</tool_call></think>\n\nThe answer is 3.'
    assert analyst_agent.parse_tool_calls(analyst_agent.THINKING.sub("", text)) == []


def test_a_thinking_trial_keeps_the_models_tokens_exactly(tok, tmp_path, monkeypatch):
    """A whole Harbor trial with thinking on: the tokens trained on are exactly the tokens generated, and each
    observation opens the next turn the way the chat template does with thinking on."""
    import test_trial_local as L
    import worlds

    shown = []
    plain = analyst_agent.scripted_turns

    def thinking_turns(memo):
        turns = [f"<think>\nStep {i}: what to look at next.\n</think>\n\n{t}" for i, t in enumerate(plain(memo))]
        shown.extend(turns)
        return turns

    monkeypatch.setattr(analyst_agent, "scripted_turns", thinking_turns)
    root = L.ROOT
    import shutil

    shutil.rmtree(root, ignore_errors=True)
    (root / "opt/tools").mkdir(parents=True)
    for f in ("worlds.py", "tools_server.py"):
        shutil.copy(L.HERE / f, root / "opt/tools" / f)
    worlds.write_world_files("northwind", root / "work/world")
    task = worlds.tasks("northwind")[2]
    result = L.run_trial(tmp_path, task, task.solution, thinking=True)

    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards["reward"] == 1.0
    meta = result.agent_result.metadata
    tokens, mask = meta["tito_tokens"], meta["tito_loss_mask"]
    generated = [t for t, m in zip(tokens, mask) if m == 1]
    assert generated == [i for turn in shown for i in tok.encode(turn + "<|im_end|>", add_special_tokens=False)]
    text = tok.decode(tokens)
    assert "<think>\n\n</think>" not in text  # thinking on: the template adds no empty blocks
    assert text.count("<|im_start|>assistant\n<think>\nStep") == len(shown)


@pytest.mark.parametrize(
    "raw",
    [
        "[1, 2]",
        "null",
        '"a string"',
        '{"name": "read_pdf", "arguments": [1, 2]}',
        '{"name": "read_pdf", "arguments": "[1, 2]"}',
    ],
)
def test_a_tool_call_that_is_not_an_object_comes_back_as_a_parse_error(raw):
    """Valid JSON of the wrong shape is the model's mistake to fix, like malformed JSON: it must not raise."""
    calls = analyst_agent.parse_tool_calls(f"<tool_call>{raw}</tool_call>")
    assert [c["name"] for c in calls] == ["_parse_error"]
    assert calls[0]["arguments"]["error"].startswith("error: could not parse tool call")
