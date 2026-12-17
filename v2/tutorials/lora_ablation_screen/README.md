# Can a LoRA screen pick the right RL ablation?

Trains the same GRPO loss-aggregation arms (`token_mean`, `sequence_mean`, `prompt_mean`) from one base model as
LoRA adapters at several ranks and at full weight, and reports whether the LoRA rankings agree with the full-weight
ranking, and how sure the screen can be about either.

The question comes from Mercor's [397B SkyRL guide](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/),
whose 13-row ablation table was all full-weight runs on a 35B model (`prompt_mean` won by 3.9 points). A cheap
screen is only useful if it ranks the arms the way the expensive runs do. This example tests that on Qwen3 0.6B,
4B and 8B. It says nothing direct about long-horizon agentic RL, where completion lengths span 2k–128k tokens.

## Design

- **Task.** GRPO on [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) levels 3–5, problems whose
  reference answer is an integer (exact-match reward on the last `\boxed{}`). Completion lengths vary by an order of
  magnitude within a batch, which is what the aggregation choice acts on. Qwen3 chat template, thinking off,
  3,072-token completions (an overlong completion scores 0).
- **Arms.** Each aggregation is trained at full weight and as a LoRA adapter on every linear layer at ranks 16, 64
  and 256 (alpha 32). 30 GRPO steps of 16 prompts × 16 samples, on-policy (temperature 1, no top-p/top-k). Prompts whose
  samples all score the same are dropped and refilled, so every step trains on 16 groups with signal.
- **Seeds are paired.** Seed *s* fixes the prompt order and the LoRA initialization, so every arm with seed *s* sees
  the same prompts. Five seeds per arm; differences between aggregations are taken within a seed.
- **Learning rates are tuned per family, not borrowed.** Full weight and each LoRA rank get a three-point sweep
  (full: 1e-6, 3e-6, 1e-5; LoRA: 1e-5, 3e-5, 1e-4) on `token_mean` with a seed the screen doesn't use, scored on
  800 held-out *training* problems. The test set never picks a learning rate.
- **Evaluation.** Greedy, on every integer-answer MATH test problem at levels 3–5 (about 2,200).
- **Statistics.** Per family: the mean and 95% CI of each aggregation over seeds, the paired difference between
  aggregations, the seed-to-seed SD (the screen's noise floor), the smallest difference five seeds can detect, and
  a paired bootstrap over seeds for the odds that the family picks the same winner as full weight.

## Files

- `lora_screen.py`: the screen. `train_arm` is one arm as one cached action on one GPU; `screen` sweeps learning
  rates, fans out the arms, and writes the report; `scale_screen` runs `screen` for several model sizes.
- `policy.py`: the trainer for both modes, and the memory plan (below).
- `vllm_generate.py`: sampling in a subprocess (so vLLM's GPU memory is released every step), returning token ids
  for token-in/token-out training.
- `screen_stats.py`, `screen_report.py`: the statistics and the HTML report (tabs: Summary, Arms, Learning rates, Cost).

## Fitting full-weight RL for 4B and 8B on one GPU

Full-weight training with fp32 weights, gradients and two AdamW moments on the GPU needs 16 bytes per parameter:
64 GB for Qwen3-4B and 131 GB for Qwen3-8B. The largest single GPU on our cluster is a 48 GB L40S. So full-weight
arms keep only a bf16 working copy on the GPU (8 GB / 16.4 GB). fp32 master weights, gradients and AdamW state live
in host RAM (ZeRO-Offload style). Each parameter's gradient is copied to the host and added into an fp32 buffer as
soon as backward produces it, so the accumulation is exact and the GPU never holds a full set of gradients. The
optimizer steps on the CPU. `arm_resources()` sizes each arm from this plan before anything runs:

| Arm | GPU | Host RAM |
| --- | --- | --- |
| 0.6B, full or LoRA | 1 × L4 | 12–22 GiB |
| 4B full | 1 × L40S | 94 GiB |
| 8B full | 1 × L40S | 169 GiB |
| 4B / 8B LoRA r16–r256 | 1 × L40S | 25–44 GiB |

A rank-256 adapter on every linear layer of Qwen3-8B is 0.7B trainable parameters, so LoRA arms move the training
model to host RAM while vLLM samples.

## Run it

```bash
python lora_screen.py --model Qwen/Qwen3-0.6B --ranks 16 --seeds 3   # 24 arms: a small first run
python lora_screen.py                          # Qwen3-0.6B: full + LoRA r16/r64/r256, 72 arms, one L4 per arm
python lora_screen.py --model Qwen/Qwen3-4B    # 72 arms, one L40S per arm
python lora_screen.py --scale                  # 0.6B, 4B and 8B in one run (216 arms), side-by-side report
```

Arm counts include the learning-rate sweep. `--ranks` and `--seeds` apply to every size under `--scale`. Each
8B full-weight arm can take most of a day on an L40S, so start small and check the arm count before `--scale`.

Needs a Hugging Face token secret named `HF_TOKEN`. Runs on a GPU cluster only: torch, transformers, peft and vLLM
are imported inside the tasks and come from the image, so the PEP 723 header lists only what the launcher imports
(including `kubernetes`, for the pod template).

<!-- RESULTS -->
