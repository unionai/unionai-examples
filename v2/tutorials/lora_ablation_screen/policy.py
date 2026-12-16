"""The trainable policy for one arm: a LoRA adapter on a frozen bf16 base, or the full model.

This module is imported by ``lora_screen.py`` at load time so it ships in the code bundle, which is why torch and
friends are imported inside functions: the launcher and the driver never need them.

Memory plan, worked out before running anything (L40S = 48 GB, L4 = 24 GB; P = parameter count):

- **Full weight, naive** (fp32 weights + fp32 grads + two fp32 AdamW moments on the GPU) needs 16 bytes per
  parameter: 9.6 GB at 0.6B, 64 GB at 4B, 131 GB at 8B. Only 0.6B fits a single GPU on the cluster.
- **Full weight, as done here** (ZeRO-Offload style): the GPU holds a bf16 working copy (2P bytes: 8 GB at 4B,
  16.4 GB at 8B) plus activations. fp32 master weights, fp32 gradients, and AdamW moments live in host RAM
  (16P bytes: 64 GB at 4B, 131 GB at 8B). Each parameter's bf16 gradient is copied to host and added into its
  fp32 accumulator as soon as backward produces it, so the GPU never holds a full set of gradients and the
  accumulation over micro-batches is exact fp32. The optimizer steps on the CPU and the result is cast back
  into the GPU copy. While vLLM samples, the bf16 copy is freed from the GPU (the host master weights are the
  source of truth) and rebuilt from them before the next training phase, so long completions get the KV cache.
- **LoRA**: the bf16 base (2P) plus fp32 adapters with their grads and AdamW moments. A rank-256 adapter on
  every linear layer of Qwen3-8B is ~0.7B parameters (11 GB with optimizer state), so before each sampling
  phase the whole training model moves to host RAM and vLLM gets the GPU to itself.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def cpu_quota() -> int:
    """CPUs this container may use (cgroup quota), not the node's core count."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, math.floor(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


class Policy:
    """Shared by both modes: token log-probs over micro-batches, and the per-step policy export."""

    def __init__(self, base_dir: str, mode: str, lr: float, lora_rank: int, lora_alpha: int, seed: int,
                 export_dir: Path, micro_batch_tokens: int, weight_decay: float = 0.0):
        import torch
        from transformers import AutoModelForCausalLM

        torch.manual_seed(seed)
        torch.set_num_threads(cpu_quota())
        self.mode, self.base_dir, self.export_dir = mode, base_dir, export_dir
        self.lora_rank = lora_rank
        self.micro_batch_tokens = micro_batch_tokens
        self.released = False  # full weight: the GPU copy is freed while vLLM samples
        model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
        model.config.use_cache = False
        if mode == "lora":
            from peft import LoraConfig, get_peft_model

            # PEFT keeps the adapter weights in fp32 on a bf16 base (autocast_adapter_dtype=True).
            model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0,
                                                     target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        self.model = model
        self.core = model.get_base_model() if mode == "lora" else model  # the *ForCausalLM, LoRA layers injected
        self.core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        self.n_trainable = sum(p.numel() for p in self.trainable)
        betas = (0.9, 0.98)
        if mode == "full":
            # fp32 master weights on the host; their .grad is the fp32 accumulator the hooks add into.
            self.master = [p.detach().float() for p in self.trainable]
            for m in self.master:
                m.grad = torch.zeros_like(m)
            model.cuda()  # moves p.data in place, so the Parameter objects (and their hooks) stay the same
            for p, m in zip(self.trainable, self.master):
                p.register_post_accumulate_grad_hook(self._offload_grad_hook(m))
            try:
                self.opt = torch.optim.AdamW(self.master, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
            except (RuntimeError, ValueError):  # older torch without the fused CPU kernel: per-tensor loop
                self.opt = torch.optim.AdamW(self.master, lr=lr, betas=betas, weight_decay=weight_decay,
                                             foreach=False)
        else:
            self.opt = torch.optim.AdamW(self.trainable, lr=lr, betas=betas, weight_decay=weight_decay)
            # Lives on the host between training phases (see module docstring).

    @staticmethod
    def _offload_grad_hook(master):
        def hook(p):
            master.grad.add_(p.grad.to("cpu"))  # bf16 grad of this micro-batch, accumulated in fp32 on the host
            p.grad = None  # the GPU never holds more than a few parameters' gradients at once
        return hook

    # --- device placement --------------------------------------------------------------------------------

    def _move(self, device: str) -> None:
        import torch

        self.model.to(device)
        for state in self.opt.state.values():
            for k, v in state.items():
                if torch.is_tensor(v) and v.dim() > 0:
                    state[k] = v.to(device)
        if device == "cpu":
            torch.cuda.empty_cache()

    def before_sampling(self) -> None:
        if self.mode == "lora":
            self._move("cpu")

    def before_training(self) -> None:
        import torch

        if self.mode == "lora":
            self._move("cuda")
        elif self.released:  # rebuild the bf16 working copy from the fp32 master weights
            with torch.no_grad():
                for p, m in zip(self.trainable, self.master):
                    p.data = m.to(torch.bfloat16).cuda(non_blocking=True)
            torch.cuda.synchronize()
            self.released = False

    def _release_gpu_copy(self) -> None:
        """Full weight: free the bf16 copy on the GPU so vLLM gets the KV cache long completions need.

        The fp32 master weights on the host are the source of truth, so nothing is lost; the Parameter objects
        (and the gradient hooks on them) stay, only their storage is swapped.
        """
        import torch

        for p in self.trainable:
            p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        torch.cuda.empty_cache()
        self.released = True

    # --- export: what the sampler loads ------------------------------------------------------------------

    def export(self, tokenizer) -> tuple[str, str | None, int]:
        """Write the current policy for vLLM. Returns (model dir, adapter dir or None, bytes written)."""
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(self.export_dir)  # LoRA: just the adapter. Full: bf16 weights in 5 GB shards.
        nbytes = sum(f.stat().st_size for f in self.export_dir.glob("*.safetensors"))
        if self.mode == "lora":
            return self.base_dir, str(self.export_dir), nbytes
        tokenizer.save_pretrained(self.export_dir)
        self._release_gpu_copy()
        return str(self.export_dir), None, nbytes

    # --- one GRPO step ------------------------------------------------------------------------------------

    def _micro_batches(self, seqs: list[tuple[list[int], list[int]]], coefs: list[float]):
        """Pack (prompt, completion) pairs, longest first, into padded micro-batches of at most N tokens."""
        order = sorted((i for i in range(len(seqs)) if coefs[i] != 0.0 and seqs[i][1]),
                       key=lambda i: -(len(seqs[i][0]) + len(seqs[i][1])))
        batch: list[int] = []
        for i in order:
            longest = max([len(seqs[j][0]) + len(seqs[j][1]) for j in batch + [i]])
            if batch and longest * (len(batch) + 1) > self.micro_batch_tokens:
                yield batch
                batch = []
            batch.append(i)
        if batch:
            yield batch

    def train_step(self, seqs: list[tuple[list[int], list[int]]], coefs: list[float], max_grad_norm: float = 1.0
                   ) -> float:
        """One optimizer step on loss = sum_i coef_i * sum_t log p(token_t), coef_i = -A_i * w_i.

        Micro-batching only changes how the sum is computed, not its value: every sequence's weight w_i was set
        over the whole step's batch before this is called. Returns the pre-clip gradient norm.
        """
        import torch
        from torch.utils.checkpoint import checkpoint

        self.model.train()
        if self.mode == "lora":
            self.opt.zero_grad(set_to_none=True)
        else:
            for m in self.master:
                m.grad.zero_()
        lm_w = self.core.get_output_embeddings().weight
        pad = 0
        for mb in self._micro_batches(seqs, coefs):
            L = max(len(seqs[i][0]) + len(seqs[i][1]) for i in mb)
            ids = torch.full((len(mb), L), pad, dtype=torch.long)
            mask = torch.zeros((len(mb), L), dtype=torch.long)
            rows, pos, tgt, coef = [], [], [], []
            for r, i in enumerate(mb):
                p_ids, c_ids = seqs[i]
                full = p_ids + c_ids
                ids[r, : len(full)] = torch.tensor(full)
                mask[r, : len(full)] = 1
                # position t predicts token t+1: completion tokens are predicted from positions P-1 .. P+C-2
                rows += [r] * len(c_ids)
                pos += list(range(len(p_ids) - 1, len(full) - 1))
                tgt += c_ids
                coef += [coefs[i]] * len(c_ids)
            ids, mask = ids.cuda(), mask.cuda()
            hidden = self.core.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            h = hidden[torch.tensor(rows, device="cuda"), torch.tensor(pos, device="cuda")]
            logp = _token_logps(h, lm_w, torch.tensor(tgt, device="cuda"), checkpoint)
            loss = (torch.tensor(coef, device="cuda") * logp).sum()
            loss.backward()
        if self.mode == "lora":
            norm = torch.nn.utils.clip_grad_norm_(self.trainable, max_grad_norm)
            self.opt.step()
        else:
            norm = torch.nn.utils.clip_grad_norm_(self.master, max_grad_norm)
            self.opt.step()  # fused AdamW on the host, over fp32 master weights
            with torch.no_grad():
                for p, m in zip(self.trainable, self.master):
                    p.copy_(m.to(torch.bfloat16))  # cast on the host, then half the bytes cross PCIe
        return float(norm)


def _token_logps(h, w, targets, checkpoint, chunk: int = 2048):
    """log p(target) for each row of h, through the LM head in chunks.

    Checkpointing each chunk means the [tokens, vocab] logits (152k columns for Qwen3) are never all alive at
    once, in the forward or the backward pass.
    """
    import torch

    def one(hc, tc, w):
        logits = (hc @ w.T).float()
        return logits.gather(-1, tc[:, None]).squeeze(-1) - torch.logsumexp(logits, -1)

    out = [checkpoint(one, h[i: i + chunk], targets[i: i + chunk], w, use_reentrant=False)
           for i in range(0, h.shape[0], chunk)]
    return torch.cat(out)
