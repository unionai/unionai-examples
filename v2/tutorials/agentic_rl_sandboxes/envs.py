"""Where everything runs: the settings, the two images and the task environments.

    trainer_env     one GPU node: SkyRL's trainer and inference engines (train.py)
    trial_env       a CPU pod per trial: the agent loop, driving a sandbox (trial.py)
    judge_env       a CPU pod per judgment: the only place an API key exists (judge.py)
    world_env       builds each world's disk once (trial.py)
    cpu_driver_env  the no-GPU entry points: smoke, rescore, branch_trial, concurrency

Every environment names its disk: a task that leaves it to cluster defaults can be evicted when the
defaults are wrong.
"""

from __future__ import annotations

import os

import flyte

MODEL = "Qwen/Qwen3-4B"  # thinking mode on: see train
JUDGE_MODEL = "claude-haiku-5-5"
JUDGE_SECRET = os.environ.get("JUDGE_SECRET", "anthropic-api-key")  # the Union secret holding the judge's key
TRAIN_WORLDS = ["northwind", "marlow"]
EVAL_WORLD = "halcyon"  # held out: never trained on
RECIPE = "v3"  # bump when worlds.py or tools_server.py change, so a new world disk is built
RUNTIME = os.environ.get("SANDBOX_RUNTIME", "microvm")  # or "gvisor" on clusters without microVM nodes

# Tools installed on every world disk, pinned so every world (and every rebuild) is the same. The tool server
# in the sandbox uses mcp 1.x; the trial pods (Harbor) use the 2.x client, which speaks to it.
WORLD_PACKAGES = ["pypdf==6.1.1", "openpyxl==3.1.5", "python-pptx==1.0.2", "reportlab==4.4.4", "mcp==1.30.0"]

# {{docs-fragment images}}
# The trial and judge pods: the sandbox plugin, Harbor and the agent's tokenizer. No GPU, no SkyRL.
cpu_image = flyte.Image.from_debian_base(name="analyst-rl", python_version=(3, 12)).with_pip_packages(
    "flyteplugins-union==0.26.2",
    "harbor==0.27.0",
    "mcp==2.3.0",
    "transformers==5.16.1",
    "anthropic==2.15.0",
    "httpx==0.29.0",
)

# The trainer: SkyRL installed from its lockfile at a pinned commit. Only `uv sync` of the lockfile resolves
# SkyRL's GPU stack (it uses SkyRL's own package indexes for flash-attn, flashinfer and the CUDA 13 torch),
# so it syncs into /opt/venv, the environment Flyte runs tasks in; the CUDA runtime comes with the wheels.
SKYRL_COMMIT = "03a1e43b28046fc1cd53f38c0cc82a7c00b0f64f"
trainer_image = (
    flyte.Image.from_debian_base(name="analyst-rl-trainer", python_version=(3, 12))
    .with_apt_packages("git", "build-essential", "libnuma-dev", "wget")
    .with_commands(
        [
            f"git clone https://github.com/NovaSky-AI/SkyRL /opt/skyrl && cd /opt/skyrl && git checkout {SKYRL_COMMIT} "
            "&& UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --frozen --inexact --extra fsdp",
        ]
    )
    .with_pip_packages(
        "flyteplugins-ray==2.15.1", "flyteplugins-union==0.26.2", "httpx==0.29.0", "ray[default]==2.60.1"
    )
)
# {{/docs-fragment images}}

# {{docs-fragment envs}}
# Settings read when this module loads. A parent task builds its children's definitions in its own pod, so
# every environment sets them as environment variables: whatever you set locally reaches every pod.
SETTINGS = {"JUDGE_SECRET": JUDGE_SECRET, "SANDBOX_RUNTIME": RUNTIME}

world_env = flyte.TaskEnvironment(
    name="analyst-rl-world",
    env_vars=SETTINGS,
    image=cpu_image,
    resources=flyte.Resources(cpu=1, memory="1Gi", disk="20Gi"),
)

# A trial pod runs the agent loop; the sandbox it drives is a child action, sized in harbor_union.
trial_env = flyte.TaskEnvironment(
    name="analyst-rl-trial",
    env_vars=SETTINGS,
    image=cpu_image,
    resources=flyte.Resources(cpu=1, memory="2Gi", disk="20Gi"),
)

# The judge is the only place an API key exists. Sandboxes never get one.
judge_env = flyte.TaskEnvironment(
    name="analyst-rl-judge",
    env_vars=SETTINGS,
    image=cpu_image,
    resources=flyte.Resources(cpu=1, memory="1Gi", disk="20Gi"),
    secrets=[flyte.Secret(key=JUDGE_SECRET, as_env_var="ANTHROPIC_API_KEY")],
)

# The GPU node: 4x L40S. Its disk holds checkpoints, exported weights, and the vLLM and uv caches.
GPU_NODE = flyte.Resources(cpu="40", memory="300Gi", gpu="L40s:4", shm="auto", disk="300Gi")


def gpu_ray_cluster():
    """A one-node Ray cluster on the GPU node: SkyRL's trainer and engines share it."""
    try:
        from flyteplugins.ray.task import HeadNodeConfig, RayJobConfig
    except ImportError:  # the CPU images load this module too, and only the trainer's image has the Ray plugin
        return None
    return RayJobConfig(head_node_config=HeadNodeConfig(requests=GPU_NODE, limits=GPU_NODE), worker_node_config=[])


# One GPU node for the whole run. Reusable (`ReusePolicy`, scoped to the run): a retried `train` lands on the
# same warm node and image, so only SkyRL's actors are re-created and the model reloaded.
trainer_env = flyte.TaskEnvironment(
    name="analyst-rl-trainer",
    env_vars=SETTINGS,
    image=trainer_image,
    plugin_config=gpu_ray_cluster(),
    resources=GPU_NODE,
    reusable=flyte.ReusePolicy(replicas=1, idle_ttl=900, scope="run"),
    # `train` calls tasks in these environments: deploying it deploys them too.
    depends_on=[world_env, trial_env, judge_env],
)

# One GPU and the trainer's image (for vLLM): `ops.evaluate` serves a model or a checkpoint on its own.
eval_env = flyte.TaskEnvironment(
    name="analyst-rl-eval",
    env_vars=SETTINGS,
    image=trainer_image,
    resources=flyte.Resources(cpu="6", memory="48Gi", gpu="L40s:1", disk="100Gi"),
    depends_on=[world_env, trial_env, judge_env],
)

# The entry points that need no GPU: smoke, rescore, branch_trial, concurrency.
cpu_driver_env = flyte.TaskEnvironment(
    name="analyst-rl-cpu-driver",
    env_vars=SETTINGS,
    image=cpu_image,
    resources=flyte.Resources(cpu=1, memory="2Gi", disk="20Gi"),
    depends_on=[world_env, trial_env, judge_env],
)
# {{/docs-fragment envs}}


def attempt_number() -> int:
    """Which attempt of the current task this is (0 first). The failure injections fire on attempt 0 only."""
    return int(os.environ.get("FLYTE_ATTEMPT_NUMBER", "0"))
