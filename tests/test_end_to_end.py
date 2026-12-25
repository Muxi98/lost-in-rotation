"""Runs the real command-line scripts on generated data, plus resume and reuse behavior."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from conftest import ROOT, TINY, make_config

from src.pipeline import train_run
from src.training.trainer import Trainer


def run(*args: str) -> str:
    result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, f"{args}\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}"
    return result.stdout + result.stderr


@pytest.mark.slow
def test_train_evaluate_compare(tmp_path: Path):
    out, data = (tmp_path / "outputs").as_posix(), (tmp_path / "data").as_posix()
    run("scripts/train.py", "+experiment=smoke_test", "device=cpu", f"paths.outputs={out}", f"paths.data={data}")
    runs = f"{out}/runs/*"
    run("scripts/evaluate.py", "--run-dir", runs, "eval=standard,robustness", "rotation=tta", "rotation.num_angles=4",
        "eval.angle_step=45", "device=cpu")
    run("scripts/evaluate.py", "--run-dir", runs, "eval=robustness,equivariance,cost,gradcam", "eval.max_samples=16",
        "eval.iterations=3", "eval.warmup=1", "eval.batch_sizes=[1,4]", "device=cpu")

    registry = pd.read_csv(tmp_path / "outputs" / "registry.csv").set_index("eval_variant")
    assert set(registry.rotation_strategy) == {"none", "tta"}
    single, tta = registry.loc["single-reflect"], registry.loc["tta4-prob-reflect"]
    for column in ("params", "flops", "test_acc", "mean_rot_acc", "consistency", "equiv_error", "cam_consistency", "latency_ms_cpu"):
        assert pd.notna(single[column]), column
    assert tta.flops == 4 * single.flops
    run_dir = Path(single.run_dir) if Path(single.run_dir).is_absolute() else ROOT / single.run_dir
    for name in ("resolved_config.yaml", "best.pt", "history.csv", "summary.json", "run.log"):
        assert (run_dir / name).exists(), name

    artifacts = tmp_path / "artifacts"
    run("scripts/compare.py", f"registry={out}/registry.csv", f"output_dir={artifacts.as_posix()}", "dpi=60")
    produced = {p.suffix for p in artifacts.iterdir()}
    assert produced == {".png", ".pdf", ".csv", ".md", ".tex"}
    for expected in ("summary_full_data", "exp1_data_efficiency", "exp2_strategies", "exp2_tta_views", "exp3_equivariance",
                     "exp4_cost", "exp5_gradcam"):
        assert list(artifacts.glob(f"{expected}*")), expected


def _tiny_run(tmp_path: Path, *extra: str):
    return make_config(*TINY["resnet_small"], f"paths.outputs={(tmp_path / 'out').as_posix()}",
                       f"paths.data={(tmp_path / 'data').as_posix()}", "batch_size=16", "min_steps_per_epoch=0", "epochs=3",
                       "logging.progress_bar=false", "logging.tensorboard=false", "rotation=train_aug_continuous", *extra)


@pytest.mark.slow
def test_interrupted_run_resumes_exactly(tmp_path, monkeypatch):
    """A run killed after epoch 1 and restarted must end with the same weights as an uninterrupted one."""
    reference = train_run(_tiny_run(tmp_path / "a"))
    save = Trainer._save_last

    def save_then_crash(self, epoch):
        save(self, epoch)
        raise KeyboardInterrupt

    monkeypatch.setattr(Trainer, "_save_last", save_then_crash)
    with pytest.raises(KeyboardInterrupt):
        train_run(_tiny_run(tmp_path / "b"))
    monkeypatch.setattr(Trainer, "_save_last", save)
    resumed = train_run(_tiny_run(tmp_path / "b"))
    first, second = (torch.load(p / "last.pt", weights_only=False)["model"] for p in (reference, resumed))
    assert all(torch.allclose(first[k].float(), second[k].float(), atol=1e-6) for k in first)


@pytest.mark.slow
def test_finished_run_is_not_retrained(tmp_path, monkeypatch):
    run_dir = train_run(_tiny_run(tmp_path))
    monkeypatch.setattr(Trainer, "fit", lambda self: pytest.fail("should reuse the checkpoint"))
    assert train_run(_tiny_run(tmp_path, "rotation.tta=true", "rotation.num_angles=4")) == run_dir
    assert (run_dir / "eval" / "tta4-prob-reflect" / "standard.json").exists()


@pytest.mark.slow
@pytest.mark.parametrize("name", ["escnn_c4", "escnn_so2", "vit_small_scratch"])
def test_other_families_train_and_reload(tmp_path, name):
    from src.pipeline import evaluate_run
    cfg = make_config(*TINY[name], f"paths.outputs={(tmp_path / 'out').as_posix()}", "epochs=1", "batch_size=32",
                      f"paths.data={(tmp_path / 'data').as_posix()}", "min_steps_per_epoch=0",
                      "logging.progress_bar=false", "logging.tensorboard=false")
    run_dir = train_run(cfg)
    before = pd.read_csv(tmp_path / "out" / "registry.csv").test_acc[0]
    evaluate_run(run_dir, ["eval=standard,equivariance,gradcam", "eval.max_samples=null"])
    assert pd.read_csv(tmp_path / "out" / "registry.csv").test_acc[0] == before, "reloaded weights must score the same"
