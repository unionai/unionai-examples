"""`train` on a Ray node: Flyte's Ray plugin connects to Ray before the task runs, shipping the working directory,
and SkyRL then connects again. With a local Ray this reproduces both ways that failed on the cluster: SkyRL's
second `ray.init`, and a retry whose working directory had grown past Ray's 512 MiB limit for shipping it."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ray = pytest.importorskip("ray")

import train as T
from skyrl_exp import make_config

EXCLUDES = ["script_mode.tar.gz", "fast*.tar.gz", ".python_history", ".code-server"]


def plugin_connects() -> None:
    """What flyteplugins-ray's `pre()` does in the cluster before every attempt of the task."""
    # With no cluster to join (RAY_ADDRESS unset), Ray starts a small local one for the test.
    local = {} if os.environ.get("RAY_ADDRESS") else {"num_cpus": 2, "include_dashboard": False}
    if not ray.is_initialized():
        ray.init(runtime_env={"working_dir": os.getcwd(), "excludes": EXCLUDES}, **local)


def as_ray_job(monkeypatch, env: dict[str, str]) -> None:
    """Runs this process as Flyte runs `train`: a submitted Ray job, whose runtime env carries the pod's environment
    to every worker. Ray reads it from this variable when `ray.init` is called."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("RAY_JOB_CONFIG_JSON_ENV_VAR", json.dumps({"runtime_env": {"env_vars": env}}))


@pytest.fixture
def task_dir(tmp_path, monkeypatch):
    """The task's working directory: the code bundle, then whatever the attempt downloads."""
    (tmp_path / "train.py").write_text("# code\n")
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture
def cfg(tmp_path):
    # One GPU: SkyRL skips its GPU peer-access probe, which needs GPUs a laptop doesn't have.
    c = make_config("Qwen/Qwen3-4B", steps=2, run_seed=0, n_tasks=16, run_name="t", gpus=1)
    c.trainer.log_path = str(tmp_path / "logs")
    return c


def download_a_model(task_dir: Path) -> None:
    """A 600 MiB file (sparse: nothing is written) where an attempt's downloads land."""
    big = task_dir / ".cache" / "huggingface" / "model.safetensors"
    big.parent.mkdir(parents=True)
    with open(big, "wb") as f:
        f.truncate(600 * 1024 * 1024)


def test_skyrl_connects_after_the_plugin(task_dir, cfg):
    plugin_connects()
    T.start_ray(cfg)  # SkyRL's initialize_ray alone raises "Maybe you called ray.init twice"
    assert ray.is_initialized()


def test_a_retry_after_downloads_still_connects(task_dir, cfg):
    plugin_connects()
    T.start_ray(cfg)  # attempt 0
    download_a_model(task_dir)
    ray.shutdown()  # attempt 0 fails; `train` shuts its Ray driver down
    plugin_connects()  # attempt 1: the plugin ships the working directory again
    T.start_ray(cfg)
    assert ray.is_initialized()


def test_without_rayignore_the_retry_cannot_ship_the_directory(task_dir):
    download_a_model(task_dir)
    with pytest.raises(Exception, match="exceeds the maximum size"):
        plugin_connects()


def test_flytes_numeric_log_level_works_for_skyrl_and_its_workers(task_dir, cfg, monkeypatch):
    """Flyte sets LOG_LEVEL to a number ("30"). SkyRL hands LOG_LEVEL to loguru, in the driver and in every
    worker, and loguru only takes level names."""
    from skyrl.train.utils.utils import configure_ray_worker_logging

    as_ray_job(monkeypatch, {"LOG_LEVEL": "30"})
    plugin_connects()
    T.start_ray(cfg)
    configure_ray_worker_logging()  # what RayPPOTrainer.__init__ calls: raised "Level '30' does not exist"

    @ray.remote
    def worker_logging() -> str:
        configure_ray_worker_logging()  # what every SkyRL policy worker calls
        return os.environ["LOG_LEVEL"]

    assert ray.get(worker_logging.remote(), timeout=120) == "WARNING"
