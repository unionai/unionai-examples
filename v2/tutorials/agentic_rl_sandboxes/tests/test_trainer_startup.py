"""`train`'s startup on a laptop, as far as it goes without GPUs: Flyte's Ray plugin connects, `start_ray`, SkyRL's
experiment, the generator SkyRL asks for, and SkyRL's trainer. The environment is what the trainer's pod gets.

Ray is told it has 4 GPUs, so SkyRL's placement group for the colocated engines can be scheduled. Two pieces are
left out: the vLLM servers (a stub client stands in; vLLM needs a GPU) and `build_models`, which starts the FSDP
workers on the GPUs. `test_start_ray.py` covers the workers' logging setup.
"""

import asyncio
import functools
import os
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ray = pytest.importorskip("ray")
from ray.cluster_utils import Cluster  # noqa: E402

import train as T  # noqa: E402
from records import FailureInjection, Rubric  # noqa: E402
from skyrl_exp import UnionExp, make_config  # noqa: E402
from test_start_ray import as_ray_job, plugin_connects  # noqa: E402

# What a `train` run's pod gets from Flyte (read from a run's spec), besides our own settings.
POD_ENV = {"LOG_LEVEL": "30", "LOG_FORMAT": "console", "USER_LOG_LEVEL": "20", "_F_SYS_PATH": "./.:./."}


class StubInferenceClient:
    """Stands in for SkyRL's HTTP inference client: what `train` reads from it is the router's address."""

    proxy_url = "http://127.0.0.1:50835"

    async def sleep(self, *args, **kwargs):
        pass

    async def wake_up(self, *args, **kwargs):
        pass


class LaptopExp(UnionExp):
    def get_inference_client(self):
        return StubInferenceClient()

    def get_trainer(self, *args, **kwargs):
        trainer = super().get_trainer(*args, **kwargs)
        trainer.build_models = lambda *a, **k: None  # the FSDP workers need GPUs
        return trainer


class MemoryStore:
    def __init__(self):
        self.files = {}

    def path(self, name):
        return f"memory://{name}"

    async def put(self, name, value):
        self.files[name] = value

    async def get(self, name):
        return self.files.get(name)


@pytest.fixture
def no_flash_attn(monkeypatch):
    """flash-attn builds only with CUDA. SkyRL's FSDP worker module imports two of its functions at load time and
    uses them only on the GPU workers, which this test doesn't start; the trainer image has the real package."""
    import types

    if "flash_attn" in sys.modules:
        return
    package, bert_padding = types.ModuleType("flash_attn"), types.ModuleType("flash_attn.bert_padding")
    bert_padding.pad_input = bert_padding.unpad_input = None
    package.bert_padding = bert_padding
    monkeypatch.setitem(sys.modules, "flash_attn", package)
    monkeypatch.setitem(sys.modules, "flash_attn.bert_padding", bert_padding)


@pytest.fixture
def gpu_cluster(tmp_path, monkeypatch):
    cluster = Cluster(initialize_head=True, head_node_args={"num_cpus": 8, "num_gpus": 4})
    monkeypatch.setenv("RAY_ADDRESS", cluster.address)
    as_ray_job(monkeypatch, POD_ENV)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (tmp_path / "train.py").write_text("# code\n")
    monkeypatch.chdir(tmp_path)
    yield cluster
    if ray.is_initialized():
        ray.shutdown()
    cluster.shutdown()


@pytest.fixture
def task_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def test_train_starts_up_to_the_trainer(gpu_cluster, task_loop, tmp_path, no_flash_attn):
    # A short run's config: 2 steps, 4 GPUs, engines colocated with training.
    cfg = make_config(T.MODEL, steps=2, run_seed=0, n_tasks=16, run_name="startup")
    cfg.trainer.log_path = str(tmp_path / "logs")
    cfg.trainer.ckpt_path = str(tmp_path / "ckpt")
    cfg.trainer.export_path = str(tmp_path / "export")
    store = MemoryStore()
    failures = FailureInjection(crash_before_checkpoint_at=1)
    trials = T.Trials(task_loop, {}, Rubric(), True, {"router_ref": store.path("router.json")})
    held_out = T.HeldOutEval(trials, store, 0, 2)
    crashes = T.InjectedCrashes(failures, "startup", tmp_path / "markers")
    make_generator = functools.partial(
        T.new_generator, trials, store, held_out, crashes, 0, False
    )  # as `train` binds it

    plugin_connects()  # Flyte's Ray plugin, before the task body
    T.start_ray(cfg)
    assert os.environ["LOG_LEVEL"] == "WARNING"
    task_ids = [f"northwind-{i}" for i in range(1, 9)] + [f"marlow-{i}" for i in range(1, 9)]
    experiment = LaptopExp(cfg, task_ids, make_generator, crashes.before_checkpoint)
    trainer = asyncio.run(asyncio.to_thread(experiment._setup_trainer))  # SkyRL's loop runs in a worker thread

    assert experiment.generator is not None and trainer.generator is experiment.generator
    assert store.files["router.json"]["url"].endswith(":50835")
