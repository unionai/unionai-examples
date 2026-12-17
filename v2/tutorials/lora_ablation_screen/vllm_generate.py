"""Sample completions with vLLM in a *subprocess*, so every bit of GPU memory it took is released when it exits.

Called by ``lora_screen.py`` once per step and once per eval. Token-in/token-out: it returns the prompt and
completion token ids vLLM actually used, and the trainer computes log-probs over exactly those ids (no
re-tokenization). Prompts arrive already rendered with the model's chat template.

    python vllm_generate.py --model <dir> [--lora <adapter dir> --lora-rank 64] --requests in.json --out out.json \
        --n 8 --max-tokens 1024 --temperature 1.0 --seed 0 --gpu-mem 0.6
"""

import argparse
import json
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--requests", required=True)  # json: list[str] prompts, chat template already applied
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    a = ap.parse_args()

    t0 = time.monotonic()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=a.model,
        dtype="bfloat16",
        enable_lora=a.lora is not None,
        max_lora_rank=a.lora_rank,
        gpu_memory_utilization=a.gpu_mem,
        max_model_len=a.max_model_len,
        enforce_eager=True,
        seed=a.seed,
    )
    t_init = time.monotonic() - t0
    with open(a.requests) as f:
        prompts = json.load(f)
    # On-policy sampling: temperature 1, no top-p/top-k truncation, so the samples come from the policy the
    # trainer differentiates. (Explicit SamplingParams also keep vLLM from applying the model's
    # generation_config defaults, which for Qwen3 are temperature 0.6 / top-p 0.95 / top-k 20.)
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=1.0, top_k=-1, max_tokens=a.max_tokens,
                        seed=a.seed)
    lora = LoRARequest("policy", 1, a.lora) if a.lora else None
    t1 = time.monotonic()
    outs = llm.generate(prompts, sp, lora_request=lora)
    t_gen = time.monotonic() - t1
    result = {
        "engine_init_s": round(t_init, 2),
        "generate_s": round(t_gen, 2),
        "groups": [
            {
                "prompt_ids": list(o.prompt_token_ids),
                "samples": [{"ids": list(c.token_ids), "text": c.text, "truncated": c.finish_reason == "length"}
                            for c in o.outputs],
            }
            for o in outs
        ],
    }
    with open(a.out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
