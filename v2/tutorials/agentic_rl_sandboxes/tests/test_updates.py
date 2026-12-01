"""How many policy updates the saved weights hold, whatever SkyRL names their directory. The synchronous trainer
names a checkpoint after the steps it finished; the fully-async one after the step it is working on, so a run
that stops at its step limit exports `global_step_<limit + 1>`."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train as T
from skyrl_exp import read_updates, track_updates


class FakeTrainer:
    """The four methods `track_updates` wraps, saving directories the way SkyRL names them."""

    def __init__(self, root: Path):
        self.root = root
        self.global_step = 0
        self.cfg = type("Cfg", (), {"trainer": type("T", (), {"export_path": str(root / "export")})()})()

    def train_critic_and_policy(self, data):
        return {"ok": True}

    def load_checkpoints(self):
        latest = sorted(self.root.glob("ckpt/global_step_*"), key=lambda p: int(p.name.rsplit("_", 1)[1]))
        if not latest:
            return 0, None
        self.global_step = int(latest[-1].name.rsplit("_", 1)[1])
        return self.global_step, str(latest[-1])

    def save_checkpoints(self):
        path = self.root / "ckpt" / f"global_step_{self.global_step}"
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def save_models(self):
        (self.root / "export" / f"global_step_{self.global_step}" / "policy").mkdir(parents=True, exist_ok=True)


def attempt(root: Path, before_checkpoint=None) -> FakeTrainer:
    trainer = FakeTrainer(root)
    track_updates(trainer, before_checkpoint)
    trainer.load_checkpoints()
    return trainer


def sync_step(t: FakeTrainer, final: bool = False):
    t.global_step += 1  # the synchronous trainer: the step's number, then its update, then its checkpoint
    t.train_critic_and_policy(None)
    t.save_checkpoints()
    if final:
        t.save_models()


def test_sync_run_exports_the_final_step_with_that_many_updates(tmp_path):
    t = attempt(tmp_path)
    for step in range(1, 3):
        sync_step(t, final=step == 2)
    assert read_updates(str(tmp_path / "export/global_step_2")) == 2
    assert T.final_export(str(tmp_path / "export"), updates=2).endswith("global_step_2/policy")


def test_fully_async_export_at_the_step_limit_is_found_by_its_updates(tmp_path):
    """The fully-async trainer at a 2-step limit: two updates, then at step 3 its end-of-epoch path saves a
    checkpoint and an export labelled 3 without training step 3."""
    t = attempt(tmp_path)
    for step in (1, 2):
        t.global_step = step
        t.train_critic_and_policy(None)
        t.save_checkpoints()
    t.global_step = 3
    t.save_checkpoints()
    t.save_models()
    assert read_updates(str(tmp_path / "export/global_step_3")) == 2
    assert T.final_export(str(tmp_path / "export"), updates=2).endswith("global_step_3/policy")
    with pytest.raises(RuntimeError, match="holds 3 updates"):
        T.final_export(str(tmp_path / "export"), updates=3)


def test_a_retry_counts_from_the_checkpoint_it_resumed(tmp_path):
    """The failures run: a crash after step 3's update, before its checkpoint. The retry resumes from step 2's
    checkpoint (2 updates), applies step 3 again and goes on: the final export holds exactly `steps` updates."""

    def crash_before_3(step):
        if step == 3 and not (tmp_path / "fired").exists():
            (tmp_path / "fired").touch()
            raise RuntimeError("injected")

    first = attempt(tmp_path, crash_before_3)
    sync_step(first)
    sync_step(first)
    with pytest.raises(RuntimeError):
        sync_step(first)  # update 3 applied, its checkpoint never written
    retry = attempt(tmp_path, crash_before_3)
    assert retry.global_step == 2
    for step in range(3, 6):
        sync_step(retry, final=step == 5)
    assert read_updates(str(tmp_path / "export/global_step_5")) == 5
    assert T.final_export(str(tmp_path / "export"), updates=5).endswith("global_step_5/policy")
