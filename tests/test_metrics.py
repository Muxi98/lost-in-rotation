"""Metrics, TTA aggregation, cost counting, Grad-CAM, losses, registry and tables, on known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import make_config, make_model

from src.analysis.registry import load_registry, update_registry
from src.analysis.reports import apply_filters, select_rows
from src.analysis.tables import write_table
from src.data.rotation import rotate
from src.eval.context import Predictor, aggregate
from src.eval.cost import count_macs
from src.eval.gradcam import grad_cam, map_similarity
from src.eval.robustness import js_divergence, pairwise_agreement, robustness_metrics
from src.training.objectives import FocalLoss, build_optimizer, build_scheduler
from src.utils.device import resolve_compute


def test_robustness_metrics_on_a_hand_made_example():
    one_hot = np.eye(3)
    #            angle 0            angle 90 (image 1 flips)   angle 45 (both flip)
    probs = np.stack([one_hot[[0, 1]], one_hot[[0, 2]], one_hot[[1, 2]]])
    table, summary = robustness_metrics(probs, np.array([0, 1]), [0, 90, 45])
    assert table.accuracy.tolist() == [1.0, 0.5, 0.0]
    assert table.in_grid.tolist() == [True, True, False]
    assert summary["consistency"] == pytest.approx(0.25)
    assert summary["max_drop"] == 1.0 and summary["flip_rate"] == 1.0


def test_pairwise_agreement_matches_brute_force():
    predictions = np.random.default_rng(0).integers(0, 4, (6, 50))
    pairs = [(predictions[i] == predictions[j]).mean() for i in range(6) for j in range(i)]
    assert pairwise_agreement(predictions, 4) == pytest.approx(np.mean(pairs))


def test_js_divergence_bounds():
    p, q = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    assert js_divergence(p, p)[0] == pytest.approx(0, abs=1e-9)
    assert js_divergence(p, q)[0] == pytest.approx(1, abs=1e-6)


def test_aggregation_methods():
    # Two weak votes for class 1, one very confident vote for class 0.
    logits = torch.tensor([[[9.0, 0.0]], [[0.0, 0.4]], [[0.0, 0.4]]])
    assert aggregate(logits, "majority_vote").argmax().item() == 1
    assert aggregate(logits, "logit_mean").argmax().item() == 0
    for method in ("prob_mean", "logit_mean", "majority_vote"):
        assert aggregate(logits, method).sum().item() == pytest.approx(1)


def test_tta_over_the_full_group_is_exactly_invariant(images):
    """Averaging over all four quarter turns makes ANY model invariant to quarter turns."""
    cfg = make_config("rotation=tta", "rotation.num_angles=4", "rotation.angle_mode=discrete_90")
    model = make_model("resnet_small").eval()
    single = Predictor(model, make_config().rotation, resolve_compute(cfg))
    averaged = Predictor(model, cfg.rotation, resolve_compute(cfg))
    assert torch.allclose(averaged(images, 90), averaged(images), atol=1e-6)
    assert not torch.allclose(single(images, 90), single(images), atol=1e-4)


def test_mac_counter_against_hand_calculation():
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.Flatten(), torch.nn.Linear(8 * 16, 5))
    assert count_macs(net, torch.rand(1, 3, 4, 4)) == 3 * 8 * 9 * 16 + 8 * 16 * 5


@pytest.mark.parametrize("name", ["resnet_small", "escnn_c4", "escnn_so2", "vit_small_scratch"])
def test_mac_counter_never_misses_a_family(name, images):
    model = make_model(name).eval()
    macs = count_macs(model, images[:1])
    assert macs > 1e5
    if name == "escnn_c4":  # plain layers after export must cost the same: nothing in escnn was overlooked
        assert count_macs(model.export(), images[:1]) == macs


@pytest.mark.parametrize("name", ["resnet_small", "escnn_c4", "escnn_so2", "vit_small_scratch"])
def test_grad_cam(name, images):
    model = make_model(name).eval()
    cam, _ = grad_cam(model, images, torch.tensor([0, 1, 2]))
    assert cam.shape == (3, 32, 32) and cam.min() >= 0 and cam.max() <= 1
    if name.startswith("escnn"):  # the explanation of an equivariant model rotates with the image
        turned, _ = grad_cam(model, rotate(images, 90), torch.tensor([0, 1, 2]))
        assert torch.allclose(rotate(turned[:, None], -90)[:, 0], cam, atol=1e-2)


def test_map_similarity():
    a = torch.rand(2, 8, 8)
    mask = torch.ones(8, 8, dtype=torch.bool)
    pearson, iou = map_similarity(a, a, mask)
    assert torch.allclose(pearson, torch.ones(2)) and torch.allclose(iou, torch.ones(2))
    assert (map_similarity(a, 1 - a, mask)[0] < -0.99).all()


def test_focal_loss_reduces_to_cross_entropy():
    logits, target = torch.randn(6, 4), torch.tensor([0, 1, 2, 3, 0, 1])
    reference = torch.nn.functional.cross_entropy(logits, target)
    assert torch.allclose(FocalLoss(0.0)(logits, target), reference)
    assert FocalLoss(2.0)(logits, target) < reference


def test_weight_decay_reaches_escnn_filters():
    model = make_model("escnn_c4")
    decayed, plain = build_optimizer(make_config().optim, model).param_groups
    filters = [p for n, p in model.named_parameters() if n.endswith(".weights")]
    assert filters and all(any(p is q for q in decayed["params"]) for p in filters)
    assert plain["weight_decay"] == 0 and len(plain["params"]) > 0


def test_schedule_warms_up_then_decays():
    cfg = make_config("optim.warmup_epochs=2").optim
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=10, epochs=10)
    rates = []
    for _ in range(100):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] < rates[10] < rates[19] == pytest.approx(1.0)
    assert rates[-1] == pytest.approx(cfg.min_lr_ratio, abs=0.01)


def test_registry_updates_rows_in_place(tmp_path):
    path = tmp_path / "registry.csv"
    update_registry(path, {"run_id": "a", "eval_variant": "single", "test_acc": 0.5, "seed": 0})
    update_registry(path, {"run_id": "a", "eval_variant": "single", "mean_rot_acc": 0.4})
    update_registry(path, {"run_id": "a", "eval_variant": "tta8", "test_acc": 0.6})
    rows = load_registry(path)
    assert len(rows) == 2
    assert rows.test_acc.tolist() == [0.5, 0.6] and rows.mean_rot_acc[0] == 0.4


def test_filters():
    rows = pd.DataFrame({"model": ["a", "b", "c"], "train_fraction": [0.1, 0.5, 1.0]})
    assert apply_filters(rows, {"train_fraction": 0.1}).model.tolist() == ["a"]
    assert apply_filters(rows, {"model": ["a", "c"]}).model.tolist() == ["a", "c"]
    assert apply_filters(rows, {"train_fraction": {"min": 0.2}}).model.tolist() == ["b", "c"]
    spec = {"filters": {"train_fraction": {"max": 0.6}}, "any_of": [{"model": "a"}, {"model": "c"}]}
    assert select_rows(rows, spec).model.tolist() == ["a"]
    with pytest.raises(KeyError, match="Unknown filter"):
        apply_filters(rows, {"nope": 1})


def test_latex_table_is_escaped_and_marks_the_best(tmp_path):
    rows = pd.DataFrame({"model": ["resnet_small", "C4"], "test_acc_mean": [0.9, 0.95], "test_acc_std": [0.01, np.nan],
                         "n_seeds": [3, 1]})
    paths = write_table(rows, ["model"], ["test_acc"], tmp_path / "t", "50% data")
    _, markdown, latex = (p.read_text(encoding="utf-8") for p in paths)
    assert r"resnet\_small" in latex and r"50\% data" in latex and r"90.00 $\pm$ 1.00" in latex
    assert r"\textbf{95.00}" in latex and "**95.00**" in markdown
