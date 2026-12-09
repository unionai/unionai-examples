"""SkyRL, configured for this example and plugged into Union through its generator.

Nothing in SkyRL's training loop changes. `UnionExp` overrides the two hooks SkyRL documents for
custom environments: the dataset and the generator. Everything else (FSDP training, vLLM engines, the router, weight sync, checkpoints) is SkyRL's own.

Only the GPU trainer image imports this module.
"""

from __future__ import annotations

import json
import math
import os
from typing import Callable, Optional

from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer


class TaskDataset:
    """The training prompts. Each item is a task id; the trial looks up the task's world and question."""

    def __init__(self, task_ids: list[str]):
        self.task_ids = list(task_ids)

    def __len__(self) -> int:
        return len(self.task_ids)

    def __getitem__(self, i: int) -> dict:
        return {
            "prompt": self.task_ids[i],
            "env_class": None,
            "env_extras": {"task_id": self.task_ids[i]},
            "uid": str(i),
        }

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def collate_fn(self, items):
        return items


def make_config(
    model: str,
    steps: int,
    run_seed: int,
    n_tasks: int,
    prompts_per_step: int = 4,
    samples_per_prompt: int = 4,
    gpus: int = 4,
    lr: float = 1e-6,
    lora_rank: int = 0,
    max_seq_len: int = 16384,
    ckpt_path: str = "/tmp/analyst-rl/ckpt",
    export_path: str = "/tmp/analyst-rl/export",
    run_name: str = "analyst-rl",
    fully_async: bool = False,
    max_staleness_steps: int = 2,
) -> SkyRLTrainConfig:
    """GRPO on full weights (or LoRA with `lora_rank`), FSDP, vLLM colocated with training on one node.

    The settings follow SkyRL's Harbor example, scaled down to one node: token-mean loss, no std
    normalization of advantages, no KL term, a checkpoint after every step so a retried task loses at
    most the step in progress, and resume from the latest checkpoint.
    """
    epochs = math.ceil(steps * prompts_per_step / n_tasks)  # enough passes over the tasks for `steps` steps
    overrides = {
        "data.train_data": ["union-tasks"],  # unused: get_train_dataset below supplies the tasks
        "trainer.policy.model.path": model,
        "trainer.seed": run_seed,
        "trainer.strategy": "fsdp",
        # Placement: the policy, its reference copy and the inference engines share every GPU of one node.
        "trainer.placement.colocate_all": True,
        "trainer.placement.policy_num_nodes": 1,
        "trainer.placement.ref_num_nodes": 1,
        "trainer.placement.policy_num_gpus_per_node": gpus,
        "trainer.placement.ref_num_gpus_per_node": gpus,
        # The algorithm: GRPO, token-mean loss, no KL term.
        "trainer.algorithm.advantage_estimator": "grpo",
        "trainer.algorithm.loss_reduction": "token_mean",
        "trainer.algorithm.grpo_norm_by_std": False,
        "trainer.algorithm.use_kl_loss": False,
        "trainer.algorithm.max_seq_len": max_seq_len,
        "trainer.policy.optimizer_config.lr": lr,
        # Batches: one update per step, over `prompts_per_step` tasks x `samples_per_prompt` trials.
        "trainer.epochs": epochs,
        "trainer.max_training_steps": steps,
        "trainer.update_epochs_per_batch": 1,
        "trainer.train_batch_size": prompts_per_step,
        "trainer.policy_mini_batch_size": prompts_per_step,
        "trainer.micro_forward_batch_size_per_gpu": 1,
        "trainer.micro_train_batch_size_per_gpu": 1,
        "trainer.eval_interval": -1,
        "trainer.eval_before_train": False,
        # Checkpoints: after every step, resumed from on a retry; the final weights exported for serving.
        "trainer.ckpt_interval": 1,
        "trainer.max_ckpts_to_keep": 2,
        "trainer.hf_save_interval": steps,
        "trainer.resume_mode": "latest",
        "trainer.ckpt_path": ckpt_path,
        "trainer.export_path": export_path,
        # Logging.
        "trainer.log_path": "/tmp/analyst-rl/logs",
        "trainer.logger": "console",
        "trainer.project_name": "analyst-rl",
        "trainer.run_name": run_name,
        # Inference: one vLLM engine per GPU, behind SkyRL's router; the trials send it token ids.
        "generator.n_samples_per_prompt": samples_per_prompt,
        "generator.batched": False,
        "generator.inference_engine.backend": "vllm",
        "generator.inference_engine.run_engines_locally": True,
        "generator.inference_engine.num_engines": gpus,
        "generator.inference_engine.tensor_parallel_size": 1,
        "generator.inference_engine.served_model_name": "policy",
        "generator.inference_engine.weight_sync_backend": "nccl",
        "generator.inference_engine.gpu_memory_utilization": 0.6,
        "generator.inference_engine.engine_init_kwargs.max_model_len": max_seq_len,
    }
    if fully_async:
        # SkyRL's fully-async mode: generation never waits for training. Half the GPUs train, half serve, and a
        # trajectory may be up to `max_staleness_steps` policy versions old (corrected by importance sampling).
        overrides.update(
            {
                "trainer.fully_async.enabled": True,
                "trainer.fully_async.max_staleness_steps": max_staleness_steps,
                "trainer.fully_async.num_parallel_generation_workers": prompts_per_step * (max_staleness_steps + 1),
                "trainer.algorithm.policy_loss_type": "rollout_is",
                "trainer.placement.colocate_all": False,
                "trainer.placement.policy_num_gpus_per_node": gpus // 2,
                "trainer.placement.ref_num_gpus_per_node": gpus // 2,
                "trainer.placement.critic_num_gpus_per_node": gpus // 2,
                "generator.inference_engine.num_engines": gpus // 2,
            }
        )
    if lora_rank:
        overrides["trainer.policy.model.lora.rank"] = lora_rank
        overrides["trainer.policy.model.lora.alpha"] = 2 * lora_rank
    return SkyRLTrainConfig.from_cli_overrides(overrides)


class UnionExp(BasePPOExp):
    """SkyRL's experiment with our tasks and our generator.

    `make_generator(cfg, tokenizer, inference_engine_client)` is supplied by the Flyte task, which
    owns the controller that launches trials; the generator it returns is kept as `generator`.
    `before_checkpoint(step)` runs before each checkpoint is written; the failure-injection run uses it
    to crash after an optimizer step and before its checkpoint. See `track_updates` for what else the
    trainer is given.
    """

    def __init__(
        self,
        cfg,
        task_ids: list[str],
        make_generator: Callable,
        before_checkpoint: Optional[Callable[[int], None]] = None,
    ):
        self.task_ids = task_ids
        self.make_generator = make_generator
        self.before_checkpoint = before_checkpoint
        self.generator = None  # the latest generator SkyRL asked for
        super().__init__(cfg)

    def get_train_dataset(self):
        return TaskDataset(self.task_ids)

    def get_eval_dataset(self):
        return None

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        self.generator = self.make_generator(cfg, tokenizer, inference_engine_client)
        return self.generator

    def get_trainer(self, *args, **kwargs):
        if self.cfg.trainer.fully_async.enabled:
            trainer = FullyAsyncRayPPOTrainer(*args, **kwargs)
        else:
            trainer = super().get_trainer(*args, **kwargs)
        track_updates(trainer, self.before_checkpoint)
        return trainer


# --- how many updates the saved weights hold ----------------------------------------------------------------

UPDATES_FILE = "union_updates.json"


def track_updates(trainer, before_checkpoint: Optional[Callable[[int], None]] = None) -> None:
    """Counts the policy updates in the weights SkyRL saves, and writes the count next to them.

    SkyRL names checkpoints and exports `global_step_<n>`, and the two trainers mean different things by `n`:
    the synchronous one, the steps finished; the fully-async one, the step being worked on, so a run that stops
    at its step limit exports `global_step_<limit + 1>` with `limit` updates in it. Counting the calls to
    `train_critic_and_policy` (one per update), plus what the checkpoint it resumed from held, says how many
    updates are in each checkpoint and export, whatever it is called. `before_checkpoint(step)` runs before
    each checkpoint is written (the failure-injection run crashes there).
    """
    count = {"at_resume": 0, "this_attempt": 0}
    total = lambda: count["at_resume"] + count["this_attempt"]  # noqa: E731
    train, load, save, export = (
        trainer.train_critic_and_policy,
        trainer.load_checkpoints,
        trainer.save_checkpoints,
        trainer.save_models,
    )

    def train_critic_and_policy(data):
        status = train(data)
        count["this_attempt"] += 1
        print(f"UPDATE_APPLIED step={trainer.global_step} updates={total()}", flush=True)
        return status

    def load_checkpoints():
        loaded = load()
        step, path = loaded[0], loaded[1]
        count["at_resume"] = read_updates(path) if path else 0
        if path and count["at_resume"] is None:
            count["at_resume"] = step  # a checkpoint without a count (an older run): trust its label
        return loaded

    def save_checkpoints():
        if before_checkpoint is not None:
            before_checkpoint(trainer.global_step)
        # The count goes into the checkpoint's directory before SkyRL writes the checkpoint: SkyRL marks it as
        # the latest last, so a resume never loads a checkpoint without its count. (Written after, a failure in
        # between would leave a resume trusting the label, one too high under the fully-async trainer.)
        expected = os.path.join(trainer.cfg.trainer.ckpt_path, f"global_step_{trainer.global_step}")
        write_updates(expected, total())
        path = save()
        if os.path.normpath(path) != os.path.normpath(expected):  # SkyRL saved elsewhere: count it there too
            write_updates(path, total())
        return path

    def save_models():
        export()
        write_updates(os.path.join(trainer.cfg.trainer.export_path, f"global_step_{trainer.global_step}"), total())

    trainer.train_critic_and_policy = train_critic_and_policy
    trainer.load_checkpoints = load_checkpoints
    trainer.save_checkpoints = save_checkpoints
    trainer.save_models = save_models


def write_updates(directory: str, updates: int) -> None:
    """Whole or not at all: a crash mid-write leaves the previous count, never a partial file."""
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, UPDATES_FILE + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"updates": updates}, f)
    os.replace(tmp, os.path.join(directory, UPDATES_FILE))


def read_updates(directory: str) -> Optional[int]:
    path = os.path.join(directory, UPDATES_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["updates"]
