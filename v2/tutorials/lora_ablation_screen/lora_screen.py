# /// script
# requires-python = ">=3.12"
# dependencies = [
#    "flyte>=2.13.0",
#    "pydantic",
#    "kubernetes",
# ]
# main = "screen"
# params = ""
# ///
"""Can a LoRA screen pick the right RL ablation? Run the same arms at LoRA and at full weight, and compare.

Mercor's 397B guide ran 13 full-weight ablations on a 35B model to pick a loss aggregation (``prompt_mean``
won by +3.9 points). This example asks whether a cheaper screen would have picked the same winner: every
loss-aggregation arm is trained with LoRA adapters (at one or more ranks) and at full weight, from the same base,
on the same prompts, and the screen reports whether the rankings agree and how sure it can be.

The task is GRPO on competition math (MATH levels 3-5, problems with an integer answer), so completion lengths
vary by an order of magnitude within a batch, which is what the aggregation choice is sensitive to. It is still
single-turn: it says nothing direct about long-horizon agentic RL, where trajectories run 2k-128k tokens.

Structure:

- ``load_math``/``prefetch``  data and base weights, cached once.
- ``train_arm``   one arm = one durable action on one GPU: sample with vLLM (subprocess, token-in/token-out),
                  score, one GRPO step with the arm's loss aggregation, repeat; then a greedy eval on the
                  validation and test sets. LoRA vs full weight is a field on the arm, not a different program.
- ``screen``      per family (full weight, LoRA rank r): pick the learning rate on the validation set, then
                  train every aggregation x seed at that rate. Reports paired differences, bootstrap odds that
                  each family picks the full-weight winner, and the seed noise of each family.
- ``scale_screen`` runs ``screen`` for several model sizes and compares them.

Run::

    python lora_screen.py                          # Qwen3-0.6B: full + LoRA r16/r64/r256, one L4 per arm
    python lora_screen.py --model Qwen/Qwen3-4B    # one L40S per arm
    python lora_screen.py --scale                  # 0.6B, 4B and 8B in one run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import statistics
import sys
import tempfile
import time
import traceback
from datetime import timedelta
from pathlib import Path
from typing import Any

import flyte
import flyte.io
import flyte.report
import policy  # the trainer (imports torch lazily); imported so it ships in the code bundle
import screen_report
import screen_stats
import vllm_generate  # the sampler script; imported so it ships in the code bundle
from pydantic import BaseModel

# {{docs-fragment image}}
# Same recipe as the rl_grpo_lora tutorial: prebuilt flashinfer kernels so vLLM never needs nvcc.
image = (
    flyte.Image.from_debian_base(name="lora-ablation-screen", python_version=(3, 12))
    .with_pip_packages("flashinfer-python", "flashinfer-cubin")
    .with_pip_packages("flashinfer-jit-cache", index_url="https://flashinfer.ai/whl/cu129")
    .with_pip_packages("vllm==0.11.0", "transformers==4.57.6", "peft>=0.13.0", "accelerate>=0.34.0",
                       "pandas", "pyarrow", "kubernetes")
)
# {{/docs-fragment image}}
HF_SECRET = flyte.Secret(key="HF_TOKEN", as_env_var="HF_TOKEN")


def _avoid_nodes(types: list[str], hosts: list[str]) -> flyte.PodTemplate:
    """Keep GPU pods off these node types and hosts (e.g. a node whose GPU dropped off the bus). A node with a
    lost GPU looks free to the scheduler, so it rejects every pod sent to it and drains the whole queue."""
    from kubernetes.client import (V1Affinity, V1Container, V1NodeAffinity, V1NodeSelector,
                                   V1NodeSelectorRequirement, V1NodeSelectorTerm, V1PodSpec)

    exprs = [V1NodeSelectorRequirement(key="node.kubernetes.io/instance-type", operator="NotIn", values=types)]
    if hosts:
        exprs.append(V1NodeSelectorRequirement(key="kubernetes.io/hostname", operator="NotIn", values=hosts))
    return flyte.PodTemplate(pod_spec=V1PodSpec(
        containers=[V1Container(name="primary")],
        affinity=V1Affinity(node_affinity=V1NodeAffinity(
            required_during_scheduling_ignored_during_execution=V1NodeSelector(
                node_selector_terms=[V1NodeSelectorTerm(match_expressions=exprs)])))))


# One g6e.48xlarge on the demo cluster reported "GPU is lost" and rejected every pod scheduled onto it.
# LORA_AVOID_HOSTS (comma-separated node names) adds hosts at launch time, without touching the arms' cache keys.
AVOID_NODES = _avoid_nodes(["g6e.48xlarge"],
                           [h for h in os.environ.get("LORA_AVOID_HOSTS", "").split(",") if h.strip()])

data_env = flyte.TaskEnvironment(name="lora-screen-data", image=image, secrets=[HF_SECRET],
                                 resources=flyte.Resources(cpu=2, memory="8Gi", disk="40Gi"))
# {{docs-fragment arm_env}}
# Defaults fit Qwen3-0.6B. The screen overrides resources per arm from the memory plan in `arm_resources`.
arm_env = flyte.TaskEnvironment(
    name="lora-screen-arm",
    image=image,
    resources=flyte.Resources(cpu=8, memory="40Gi", gpu=flyte.GPU("L4", 1), disk="60Gi", shm="auto"),
    env_vars={"VLLM_USE_V1": "1", "TOKENIZERS_PARALLELISM": "false"},
    pod_template=AVOID_NODES,
)
# {{/docs-fragment arm_env}}
driver_env = flyte.TaskEnvironment(name="lora-screen-driver", image=image,
                                   resources=flyte.Resources(cpu=2, memory="4Gi"), depends_on=[data_env, arm_env])


# --- config -------------------------------------------------------------------------------------------


# {{docs-fragment arms}}
class Arm(BaseModel):
    """One row of the ablation table. Everything that defines the arm is here, so it's the cache key."""

    loss_agg: str  # token_mean | sequence_mean | prompt_mean
    mode: str  # lora | full
    lr: float
    seed: int = 0  # fixes the prompt order and the LoRA init; shared across arms, so comparisons are paired
    lora_rank: int = 0  # 0 for full weight

    @property
    def family(self) -> str:
        return "full" if self.mode == "full" else f"lora-r{self.lora_rank}"

    @property
    def name(self) -> str:
        return f"{self.family}-{self.loss_agg}-lr{self.lr:g}-s{self.seed}"


class ScreenConfig(BaseModel):
    """What every arm shares. Changing a field here retrains every arm; changing the Plan does not.

    The algorithm defaults follow the config Mercor ran its 35B ablations with (ApexAgents-SkyRL-Recipe,
    scripts/run_qwen36_35b_fully_async.sh): 16 prompts x 16 samples, GRPO advantages without std
    normalization, zero-variance groups dropped and refilled so every step trains on 16 groups with signal,
    AdamW betas (0.9, 0.98) and weight decay 0.01. ``v1()`` is the earlier, cheaper setup, for comparison.
    """

    base_model: str = "Qwen/Qwen3-0.6B"
    steps: int = 30
    prompts_per_step: int = 16  # groups with signal per step (refill=True keeps sampling until there are this many)
    group_size: int = 16
    max_tokens: int = 3072
    thinking: bool = False  # Qwen3 thinking mode
    std_norm: bool = False  # GRPO std normalization of advantages (Mercor: grpo_norm_by_std=false)
    refill: bool = True  # drop zero-variance groups and sample more prompts until the step is full
    weight_decay: float = 0.01
    micro_batch_tokens: int = 8192
    lora_alpha: int = 32  # fixed alpha, so the adapter's effective scale is alpha / rank
    levels: list[int] = [3, 4, 5]
    n_val: int = 800  # held out from MATH train; used only to pick learning rates
    n_test: int = 0  # 0 = every integer-answer MATH test problem at these levels

    @classmethod
    def v1(cls, base_model: str) -> "ScreenConfig":
        """The first version of this screen: 8 samples, 1024 tokens, std-normalized advantages, no filtering."""
        return cls(base_model=base_model, group_size=8, max_tokens=1024, std_norm=True, refill=False,
                   weight_decay=0.0)


class Plan(BaseModel):
    """Which arms to run. Arms already trained come back from cache when the plan grows."""

    lora_ranks: list[int] = [16, 64, 256]  # does adapter capacity change how noisy (and how faithful) the screen is?
    aggregations: list[str] = ["token_mean", "sequence_mean", "prompt_mean"]
    seeds: list[int] = [0, 1, 2, 3, 4]
    tune_agg: str = "token_mean"  # the learning rate is picked on this aggregation, then used for all three
    tune_seed: int = 100  # a seed the main arms don't use, so picking the LR can't favor a main arm
    lr_grid: dict[str, list[float]] = {"full": [1e-6, 3e-6, 1e-5], "lora": [1e-5, 3e-5, 1e-4]}
    fixed_lr: dict[str, float] = {}  # mode ("full" | "lora") -> learning rate; set to skip that mode's sweep
    gpu: str = ""  # GPU type for every arm, overriding the memory plan's pick (e.g. "L40s" when the L4s are busy)
    hold: list[str] = []  # arm names to leave out of this run (still training in another run); they show as gaps
# {{/docs-fragment arms}}


class QA(BaseModel):
    question: str
    answer: str
    level: int
    subject: str


class StepLog(BaseModel):
    step: int
    mean_reward: float
    mean_len: float
    len_cv: float  # coefficient of variation of completion length: what aggregation choices are sensitive to
    truncated: float  # fraction of completions that hit max_tokens
    no_signal: float  # fraction of sampled prompt groups where every sample scored the same (zero advantage)
    grad_norm: float
    sampled: int = 0  # prompt groups generated this step (more than prompts_per_step when refilling)
    kept: int = 0  # groups trained on
    rounds: int = 1  # vLLM calls this step
    agg_tv: float = 0.0  # how differently token_mean and prompt_mean spread this batch's gradient (0 = identical)
    export_s: float
    engine_init_s: float
    generate_s: float
    train_s: float


class ArmResult(BaseModel):
    arm: Arm
    val_acc: float
    test_acc: float
    test_correct: str  # one character per test question, "1" = correct; lets the report pair by question
    history: list[StepLog]
    seconds_total: float
    policy_bytes: int  # what moves trainer -> sampler each step: an adapter or a whole model
    trainable_params: int
    gpu: str


# --- the memory plan ----------------------------------------------------------------------------------

# (params, hidden, intermediate, layers, q width, kv width), from each model's config.json.
ARCH = {
    "Qwen/Qwen3-0.6B": (0.60e9, 1024, 3072, 28, 2048, 1024),
    "Qwen/Qwen3-4B": (4.02e9, 2560, 9728, 36, 4096, 1024),
    "Qwen/Qwen3-8B": (8.19e9, 4096, 12288, 36, 4096, 1024),
}


def lora_params(model: str, rank: int) -> int:
    _, h, i, n, q, kv = ARCH[model]
    per_layer = (h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h)  # q, k, v, o, gate, up, down
    return n * rank * per_layer


def arm_resources(model: str, mode: str, rank: int = 0, gpu_override: str = "") -> flyte.Resources:
    """Resources for one arm, from the memory plan in policy.py. Worked out before running, not tuned after."""
    p = ARCH[model][0]
    gb = p / 1e9
    small = p < 2e9
    gpu = "L4" if small else "L40s"  # 24 GB is enough below ~2B; the 4B and 8B arms need a 48 GB L40S
    # Python + torch, vLLM's host side and the page cache. Small models get less, so their arms fit a
    # single-GPU node (8 vCPU / 32 GiB) instead of waiting for a 4-GPU one.
    overhead = 10 if small else 16
    if mode == "full":
        # fp32 master + fp32 grad + 2 AdamW moments (16 B/param), the bf16 export in /dev/shm (2 B/param),
        # and one save shard in flight (at most 5 GB).
        host_gb = 18 * gb + min(5, 2 * gb) + overhead
        cpu = 6 if small else 12  # the AdamW step and the gradient adds run on these
    else:
        # bf16 base parked on the host while vLLM samples (2 B/param), plus adapter weights, grads and moments
        # (16 B per adapter param).
        host_gb = 2 * gb + 16 * lora_params(model, rank) / 1e9 + overhead
        cpu = 6
    return flyte.Resources(cpu=cpu, memory=f"{math.ceil(host_gb)}Gi", gpu=flyte.GPU(gpu_override or gpu, 1),
                           disk=f"{math.ceil(3 * gb + 30)}Gi", shm="auto")


# --- data ---------------------------------------------------------------------------------------------


INSTRUCTION = ("Solve the following math problem. Reason step by step, and put the final answer in \\boxed{{}}.\n\n"
               "{q}")
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus"]


def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...}, braces matched."""
    i = text.rfind("\\boxed")
    j = text.find("{", i) if i >= 0 else -1
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1: k]
    return None


def as_integer(ans: str | None) -> int | None:
    if ans is None:
        return None
    a = ans.strip().strip("$ ").rstrip(".")
    a = re.sub(r"\\text\{(.*?)\}", r"\1", a)
    for junk in ("\\!", "\\,", "{,}", ",", "\\%", "%", "^\\circ", "^{\\circ}", "\\$", " "):
        a = a.replace(junk, "")
    try:
        x = float(a)
    except ValueError:
        return None
    return int(x) if x.is_integer() else None


def reward(completion: str, answer: str) -> float:
    got = as_integer(last_boxed(completion))
    return 1.0 if got is not None and got == int(answer) else 0.0


@data_env.task(cache="auto")
async def load_math(levels: list[int], n_val: int, n_test: int, max_chars: int = 2500
                    ) -> tuple[list[QA], list[QA], list[QA]]:
    """MATH (Hendrycks) problems whose reference answer is an integer, so the reward is exact match."""
    import random

    import pandas as pd
    from huggingface_hub import hf_hub_download

    def load(split: str) -> list[QA]:
        rows = []
        for s in SUBJECTS:
            path = hf_hub_download("EleutherAI/hendrycks_math", f"{s}/{split}-00000-of-00001.parquet",
                                   repo_type="dataset")
            for r in pd.read_parquet(path).itertuples():
                lvl = r.level.removeprefix("Level ")
                ans = as_integer(last_boxed(r.solution))
                if lvl.isdigit() and int(lvl) in levels and ans is not None and len(r.problem) <= max_chars:
                    rows.append(QA(question=r.problem, answer=str(ans), level=int(lvl), subject=s))
        return rows

    train, test = load("train"), load("test")
    random.Random(0).shuffle(train)
    if n_test:
        test = random.Random(0).sample(test, n_test)
    return train[n_val:], train[:n_val], test


@data_env.task(cache="auto")
async def prefetch(base_model: str) -> flyte.io.Dir:
    from huggingface_hub import snapshot_download

    local = await asyncio.to_thread(snapshot_download, base_model, allow_patterns=["*.json", "*.safetensors", "*.txt",
                                                                                  "*.model", "tokenizer*"])
    return await flyte.io.Dir.from_local(local)


# --- the GRPO step: where the arms differ -------------------------------------------------------------


# {{docs-fragment aggregation}}
def sequence_weights(lengths: list[int], groups: list[int], loss_agg: str) -> list[float]:
    """Per-sequence weight w_i such that loss = -sum_i A_i * w_i * sum_t log p(t).

    token_mean     one pool of tokens: long completions dominate the gradient
    sequence_mean  every completion counts equally, whatever its length (original GRPO)
    prompt_mean    every prompt group counts equally; tokens are pooled within the group (DAPO-style)
    """
    n_seq, n_tok = len(lengths), sum(lengths)
    if loss_agg == "token_mean":
        return [1.0 / n_tok] * n_seq
    if loss_agg == "sequence_mean":
        return [1.0 / (n_seq * max(L, 1)) for L in lengths]
    if loss_agg == "prompt_mean":
        group_tok: dict[int, int] = {}
        for g, L in zip(groups, lengths):
            group_tok[g] = group_tok.get(g, 0) + L
        n_groups = len(group_tok)
        return [1.0 / (n_groups * max(group_tok[g], 1)) for g in groups]
    raise ValueError(loss_agg)
# {{/docs-fragment aggregation}}


def advantages(rewards: list[float], groups: list[int], std_norm: bool = False) -> list[float]:
    """GRPO advantages: reward minus the group mean, divided by the group std only if std_norm."""
    by: dict[int, list[float]] = {}
    for g, r in zip(groups, rewards):
        by.setdefault(g, []).append(r)
    stats = {g: (statistics.fmean(v), statistics.pstdev(v) if std_norm else 1.0) for g, v in by.items()}
    return [(r - stats[g][0]) / (stats[g][1] + (1e-4 if std_norm else 0.0)) for g, r in zip(groups, rewards)]


def agg_tv(lengths: list[int], groups: list[int], adv: list[float]) -> float:
    """Total-variation distance between how token_mean and prompt_mean split the step's gradient over sequences.

    A sequence's share of the gradient is |A_i| * w_i * L_i (its weight times the tokens it sums over). 0 means the
    two aggregations train on this batch identically; the bigger the cross-prompt length spread, the bigger this.
    """
    def share(agg: str) -> list[float]:
        m = [abs(a) * w * L for a, w, L in zip(adv, sequence_weights(lengths, groups, agg), lengths)]
        s = sum(m)
        return [x / s for x in m] if s else m

    return 0.5 * sum(abs(a - b) for a, b in zip(share("token_mean"), share("prompt_mean")))


def render(tok, question: str, thinking: bool = False) -> str:
    return tok.apply_chat_template([{"role": "user", "content": INSTRUCTION.format(q=question)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)


async def _sample(model_dir: str, lora_dir: str | None, lora_rank: int, prompts: list[str], n: int,
                  cfg: ScreenConfig, temperature: float, seed: int, workdir: Path) -> dict:
    import torch

    free, total = torch.cuda.mem_get_info()
    gpu_mem = min(0.88, (free - 2 * 2**30) / total)  # whatever the trainer isn't holding, minus a margin
    if gpu_mem < 0.2:
        raise RuntimeError(f"only {free / 2**30:.1f} GiB free for vLLM; the memory plan is wrong for this GPU")
    req, out = workdir / "req.json", workdir / "out.json"
    req.write_text(json.dumps(prompts))
    cmd = [sys.executable, vllm_generate.__file__, "--model", model_dir, "--requests", str(req), "--out", str(out),
           "--n", str(n), "--max-tokens", str(cfg.max_tokens), "--max-model-len", str(cfg.max_tokens + 1088),
           "--temperature", str(temperature), "--seed", str(seed), "--gpu-mem", f"{gpu_mem:.3f}"]
    if lora_dir:
        cmd += ["--lora", lora_dir, "--lora-rank", str(lora_rank)]
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    proc = await asyncio.create_subprocess_exec(*cmd, env=env)
    if await proc.wait() != 0:
        raise RuntimeError(f"vLLM sampling failed with exit code {proc.returncode}")
    return json.loads(out.read_text())


# {{docs-fragment train_arm}}
@arm_env.task(cache="auto", retries=1, timeout=flyte.Timeout(max_runtime=timedelta(hours=30)))  # 8B full weight at 40 steps runs ~20h
async def train_arm(base: flyte.io.Dir, arm: Arm, cfg: ScreenConfig, train: list[QA], val: list[QA],
                    test: list[QA]) -> ArmResult:
    import random

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # trainer only, not vLLM
    import torch
    from transformers import AutoTokenizer

    t_start = time.monotonic()
    local_base = await base.download()
    tok = AutoTokenizer.from_pretrained(local_base)
    work = Path(tempfile.mkdtemp(prefix=f"{arm.name}-"))
    # A full-weight policy is a whole model per step: write it to RAM-backed /dev/shm, not the container disk.
    export_root = Path("/dev/shm") if arm.mode == "full" and Path("/dev/shm").is_dir() else work
    pol = policy.Policy(local_base, arm.mode, arm.lr, arm.lora_rank, cfg.lora_alpha, arm.seed,
                        export_dir=export_root / f"policy-{arm.name}", micro_batch_tokens=cfg.micro_batch_tokens,
                        weight_decay=cfg.weight_decay)

    # Same seed, same prompt stream, in every arm. With refill, a step consumes prompts from the stream until it
    # has prompts_per_step groups with signal, so arms that learn differently drift apart in the stream, as they
    # do in Mercor's async trainer.
    order = list(range(len(train)))
    random.Random(arm.seed).shuffle(order)
    cursor, keep_rate = 0, 0.5
    history: list[StepLog] = []
    for step in range(cfg.steps):
        pol.before_sampling()
        t0 = time.monotonic()
        model_dir, lora_dir, policy_bytes = pol.export(tok)
        export_s = time.monotonic() - t0
        kept: list[tuple[QA, dict, list[float]]] = []
        sampled_rewards, sampled_trunc, sampled_lens, zero_var = [], [], [], []
        rounds, init_s, gen_s = 0, 0.0, 0.0
        while len(kept) < cfg.prompts_per_step and rounds < (4 if cfg.refill else 1):
            need = cfg.prompts_per_step - len(kept)
            # oversample by the running keep rate, so one vLLM call usually fills the step
            k = need if not cfg.refill else min(4 * cfg.prompts_per_step, math.ceil(1.25 * need / max(keep_rate, 0.2)))
            batch = [train[order[(cursor + j) % len(order)]] for j in range(k)]
            cursor += k
            out = await _sample(model_dir, lora_dir, arm.lora_rank, [render(tok, b.question, cfg.thinking) for b in batch],
                                cfg.group_size, cfg, 1.0, arm.seed * 100_000 + step * 10 + rounds, work)
            rounds, init_s, gen_s = rounds + 1, init_s + out["engine_init_s"], gen_s + out["generate_s"]
            for qa, grp in zip(batch, out["groups"]):
                rs = [reward(s["text"], qa.answer) for s in grp["samples"]]
                sampled_rewards += rs
                sampled_trunc += [s["truncated"] for s in grp["samples"]]
                sampled_lens += [len(s["ids"]) for s in grp["samples"]]
                zero_var.append(len(set(rs)) == 1)
                if not (cfg.refill and len(set(rs)) == 1) and len(kept) < cfg.prompts_per_step:
                    kept.append((qa, grp, rs))
            keep_rate = 0.5 * keep_rate + 0.5 * (sum(not z for z in zero_var[-k:]) / k)
        seqs, groups, rewards = [], [], []
        for g, (_, grp, rs) in enumerate(kept):
            for s, r in zip(grp["samples"], rs):
                seqs.append((grp["prompt_ids"], s["ids"]))
                groups.append(g)
                rewards.append(r)
        adv = advantages(rewards, groups, cfg.std_norm)
        lengths = [len(c) for _, c in seqs]
        weights = sequence_weights(lengths, groups, arm.loss_agg) if seqs else []

        pol.before_training()
        t0 = time.monotonic()
        grad_norm = pol.train_step(seqs, [-a * w for a, w in zip(adv, weights)]) if seqs else 0.0
        history.append(StepLog(
            step=step, mean_reward=round(statistics.fmean(sampled_rewards), 4),
            mean_len=round(statistics.fmean(sampled_lens), 1),
            len_cv=round(statistics.pstdev(sampled_lens) / max(statistics.fmean(sampled_lens), 1), 3),
            truncated=round(statistics.fmean(sampled_trunc), 3), no_signal=round(statistics.fmean(zero_var), 3),
            grad_norm=round(grad_norm, 4), export_s=round(export_s, 1), engine_init_s=round(init_s, 2),
            generate_s=round(gen_s, 2), train_s=round(time.monotonic() - t0, 1), sampled=len(zero_var),
            kept=len(kept), rounds=rounds, agg_tv=round(agg_tv(lengths, groups, adv), 4) if seqs else 0.0))
        print(json.dumps(history[-1].model_dump()), flush=True)

    # held-out eval: greedy, one sample per question, validation and test in one vLLM call
    pol.before_sampling()
    model_dir, lora_dir, policy_bytes = pol.export(tok)
    ev = await _sample(model_dir, lora_dir, arm.lora_rank, [render(tok, q.question, cfg.thinking) for q in val + test],
                       1, cfg, 0.0, 0, work)
    correct = [reward(g["samples"][0]["text"], qa.answer) for qa, g in zip(val + test, ev["groups"])]
    v, t = correct[: len(val)], correct[len(val):]
    return ArmResult(arm=arm, val_acc=round(statistics.fmean(v), 4), test_acc=round(statistics.fmean(t), 4),
                     test_correct="".join(str(int(c)) for c in t), history=history,
                     seconds_total=round(time.monotonic() - t_start, 1), policy_bytes=policy_bytes,
                     trainable_params=pol.n_trainable, gpu=torch.cuda.get_device_name())
# {{/docs-fragment train_arm}}


@arm_env.task(cache="auto", retries=1)
async def eval_base(base: flyte.io.Dir, cfg: ScreenConfig, val: list[QA], test: list[QA]) -> tuple[float, float]:
    from transformers import AutoTokenizer

    local_base = await base.download()
    tok = AutoTokenizer.from_pretrained(local_base)
    work = Path(tempfile.mkdtemp(prefix="base-"))
    ev = await _sample(local_base, None, 0, [render(tok, q.question, cfg.thinking) for q in val + test], 1, cfg, 0.0,
                       0, work)
    correct = [reward(g["samples"][0]["text"], qa.answer) for qa, g in zip(val + test, ev["groups"])]
    return round(statistics.fmean(correct[: len(val)]), 4), round(statistics.fmean(correct[len(val):]), 4)


class ProbeResult(BaseModel):
    """What the base model's samples look like under one setting, before any arm is trained."""

    base_model: str
    max_tokens: int
    thinking: bool
    n_prompts: int
    group_size: int
    accuracy: float
    truncated: float
    len_p10: int
    len_p50: int
    len_p90: int
    len_cv: float  # over all samples
    between_prompt_cv: float  # CV of the per-prompt mean length: what separates token_mean from prompt_mean
    zero_variance: float  # fraction of groups a refill would drop
    agg_tv: float  # token_mean vs prompt_mean, over the groups with signal, advantages as configured
    generate_s: float


# {{docs-fragment probe}}
@arm_env.task(cache="auto", retries=1)
async def probe(base: flyte.io.Dir, cfg: ScreenConfig, train: list[QA], n_prompts: int = 48) -> ProbeResult:
    """Sample the base model the way step 0 of an arm would, and measure the lever before paying for a screen.

    If token_mean and prompt_mean would spread the gradient almost identically (agg_tv near 0), no number of
    seeds will separate them, so check this first.
    """
    from transformers import AutoTokenizer

    local_base = await base.download()
    tok = AutoTokenizer.from_pretrained(local_base)
    work = Path(tempfile.mkdtemp(prefix="probe-"))
    batch = random.Random(0).sample(train, n_prompts)
    out = await _sample(local_base, None, 0, [render(tok, b.question, cfg.thinking) for b in batch], cfg.group_size,
                        cfg, 1.0, 0, work)
    lens, trunc, rew, per_prompt, zero = [], [], [], [], []
    seqs_l, groups, rewards = [], [], []
    for g, (qa, grp) in enumerate(zip(batch, out["groups"])):
        rs = [reward(s["text"], qa.answer) for s in grp["samples"]]
        ls = [len(s["ids"]) for s in grp["samples"]]
        lens += ls
        trunc += [s["truncated"] for s in grp["samples"]]
        rew += rs
        per_prompt.append(statistics.fmean(ls))
        zero.append(len(set(rs)) == 1)
        if len(set(rs)) > 1:
            seqs_l += ls
            groups += [g] * len(ls)
            rewards += rs
    q = statistics.quantiles(lens, n=10)
    adv = advantages(rewards, groups, cfg.std_norm)
    return ProbeResult(
        base_model=cfg.base_model, max_tokens=cfg.max_tokens, thinking=cfg.thinking, n_prompts=n_prompts,
        group_size=cfg.group_size, accuracy=round(statistics.fmean(rew), 4), truncated=round(statistics.fmean(trunc), 4),
        len_p10=int(q[0]), len_p50=int(statistics.median(lens)), len_p90=int(q[-1]),
        len_cv=round(statistics.pstdev(lens) / statistics.fmean(lens), 3),
        between_prompt_cv=round(statistics.pstdev(per_prompt) / statistics.fmean(per_prompt), 3),
        zero_variance=round(statistics.fmean(zero), 3), agg_tv=round(agg_tv(seqs_l, groups, adv), 4) if seqs_l else 0.0,
        generate_s=out["generate_s"])


@driver_env.task
async def probe_settings(cfgs: list[ScreenConfig]) -> list[ProbeResult]:
    """Probe several (model, max_tokens, thinking) settings in parallel. A failed setting is left out."""
    data = await load_math(cfgs[0].levels, cfgs[0].n_val, cfgs[0].n_test)
    bases = {m: prefetch(m) for m in {c.base_model for c in cfgs}}
    bases = dict(zip(bases, await asyncio.gather(*bases.values())))
    outs = await asyncio.gather(*(
        probe.override(resources=arm_resources(c.base_model, "lora", 16))(bases[c.base_model], c, data[0])
        for c in cfgs), return_exceptions=True)
    return [o for o in outs if isinstance(o, ProbeResult)]
# {{/docs-fragment probe}}


# --- the screen ----------------------------------------------------------------------------------------


class ScreenSummary(BaseModel):
    cfg: ScreenConfig
    plan: Plan
    base_val: float
    base_test: float
    n_train: int
    n_val: int
    n_test: int
    chosen_lr: dict[str, float]  # family -> learning rate picked on the validation set
    sweep: list[ArmResult]
    results: list[ArmResult]
    failed: list[str]  # arms that failed after retries: gaps in the table
    stats: dict[str, Any]  # screen_stats.analyze() over the test accuracies


def _clean(x):
    """NaN -> None so the summary serializes."""
    if isinstance(x, float):
        return None if math.isnan(x) else x
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


# {{docs-fragment screen}}
@driver_env.task(report=True)
async def screen(cfg: ScreenConfig = ScreenConfig(), plan: Plan = Plan()) -> ScreenSummary:
    (train, val, test), base = await asyncio.gather(load_math(cfg.levels, cfg.n_val, cfg.n_test),
                                                    prefetch(cfg.base_model))
    base_task = asyncio.create_task(
        eval_base.override(resources=arm_resources(cfg.base_model, "lora", 16, plan.gpu))(base, cfg, val, test))
    progress = screen_report.Progress(cfg.base_model)

    async def run(arm: Arm) -> ArmResult | None:
        if arm.name in plan.hold:
            return None
        progress.started(arm.name, arm.family)
        await progress.flush()
        try:
            res = await train_arm.override(resources=arm_resources(cfg.base_model, arm.mode, arm.lora_rank, plan.gpu))(
                base, arm, cfg, train, val, test)
        except Exception:  # a failed arm is a gap in the table, not a dead screen
            progress.finished(arm.name, None, traceback.format_exc(limit=1))
            await progress.flush()
            return None
        progress.finished(arm.name, res.test_acc, None)
        await progress.flush()
        return res

    async def family(mode: str, rank: int) -> tuple[list[ArmResult], list[ArmResult], float | None]:
        if mode in plan.fixed_lr:  # the rate was picked by an earlier sweep
            lr = plan.fixed_lr[mode]
            main = await asyncio.gather(*(run(Arm(loss_agg=agg, mode=mode, lr=lr, seed=s, lora_rank=rank))
                                          for agg in plan.aggregations for s in plan.seeds))
            return [], [r for r in main if r], lr
        # 1. pick this family's learning rate on the validation set (one aggregation, a seed the screen won't use)
        sweep = await asyncio.gather(*(run(Arm(loss_agg=plan.tune_agg, mode=mode, lr=lr, seed=plan.tune_seed,
                                               lora_rank=rank)) for lr in plan.lr_grid[mode]))
        sweep = [r for r in sweep if r]
        if not sweep:
            return [], [], None
        lr = max(sweep, key=lambda r: (r.val_acc, -r.arm.lr)).arm.lr
        # 2. every aggregation x seed at that rate
        main = await asyncio.gather(*(run(Arm(loss_agg=agg, mode=mode, lr=lr, seed=s, lora_rank=rank))
                                      for agg in plan.aggregations for s in plan.seeds))
        return sweep, [r for r in main if r], lr

    fams = [("full", 0)] + [("lora", r) for r in plan.lora_ranks]
    outs = await asyncio.gather(*(family(m, r) for m, r in fams))
    sweep = [r for s, _, _ in outs for r in s]
    results = [r for _, m, _ in outs for r in m]
    chosen = {("full" if m == "full" else f"lora-r{r}"): lr for (m, r), (_, _, lr) in zip(fams, outs) if lr}

    acc: dict[str, dict[str, dict[int, float]]] = {}
    for r in results:
        acc.setdefault(r.arm.family, {}).setdefault(r.arm.loss_agg, {})[r.arm.seed] = r.test_acc
    base_val, base_test = await base_task
    summary = ScreenSummary(cfg=cfg, plan=plan, base_val=base_val, base_test=base_test, n_train=len(train),
                            n_val=len(val), n_test=len(test), chosen_lr=chosen, sweep=sweep, results=results,
                            failed=progress.failed_names(), stats=_clean(screen_stats.analyze(acc)))
    await screen_report.write(summary)
    return summary
# {{/docs-fragment screen}}


class ScaleRequest(BaseModel):
    cfg: ScreenConfig
    plan: Plan


DEFAULT_SCALE = [
    ScaleRequest(cfg=ScreenConfig(base_model="Qwen/Qwen3-0.6B"), plan=Plan(lora_ranks=[16, 64, 256])),
    ScaleRequest(cfg=ScreenConfig(base_model="Qwen/Qwen3-4B"), plan=Plan(lora_ranks=[16, 64, 256])),
    ScaleRequest(cfg=ScreenConfig(base_model="Qwen/Qwen3-8B"), plan=Plan(lora_ranks=[16, 64, 256])),
]


@driver_env.task(report=True)
async def scale_screen(requests: list[ScaleRequest] = DEFAULT_SCALE) -> list[ScreenSummary]:
    """The same screen at several model sizes, side by side. Each size is its own `screen` with its own report."""
    outs = await asyncio.gather(*(screen(r.cfg, r.plan) for r in requests), return_exceptions=True)
    done = [o for o in outs if isinstance(o, ScreenSummary)]
    await screen_report.write_scale(done, [f"{r.cfg.base_model}: {o!r}" for r, o in zip(requests, outs)
                                           if not isinstance(o, ScreenSummary)])
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", choices=sorted(ARCH))
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--scale", action="store_true",
                    help="0.6B, 4B and 8B in one run, with --ranks and --seeds (ignores --model)")
    a = ap.parse_args()
    flyte.init_from_config()
    plan = Plan(lora_ranks=a.ranks, seeds=list(range(a.seeds)))
    if a.scale:
        print(flyte.run(scale_screen, requests=[ScaleRequest(cfg=r.cfg, plan=plan) for r in DEFAULT_SCALE]).url)
    else:
        print(flyte.run(screen, cfg=ScreenConfig(base_model=a.model), plan=plan).url)
