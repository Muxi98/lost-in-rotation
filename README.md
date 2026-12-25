# Lost in Rotation

**Enforcing Rotation Symmetry in Satellite Imagery VS. Learning**

Deep Learning course project (0460217) · Adi Friedlander, Amit Cohen, Yuval Mishalov

A satellite image has no canonical "up": a harbor is a harbor from any heading. Standard CNNs do not know this.
We compare four ways to deal with it:

| Approach | How | In this repository |
|---|---|---|
| **Ignore** | Train a standard network on upright images | `rotation=none` |
| **Learn** | Rotate training images at random (data augmentation) | `rotation=train_aug_90`, `rotation=train_aug_continuous` |
| **Enforce** | Build the symmetry into the layers (group-equivariant CNNs) | `model=escnn_c4`, `escnn_c8`, `escnn_so2` |
| **Correct** | Average predictions over rotated copies at test time (TTA) | `rotation=tta`, on any trained checkpoint |

> **Research question.** What are the trade-offs between learning, enforcing and correcting rotation invariance, in accuracy,
> data efficiency, robustness and compute, compared with a standard CNN and small Vision Transformers?

Experiments run on **EuroSAT** (27,000 images, 10 classes) and **NWPU-RESISC45** (31,500 images, 45 classes). EuroSAT is close to
saturated with full data (about 98.5% for a ResNet-50 in Helber et al., 2019), so the informative comparisons are the low-data
regime and RESISC45.

**Contents:** [Quick start](#quick-start) · [Repository layout](#repository-layout) · [Environment setup](#environment-setup) ·
[Datasets](#datasets) · [Running experiments](#running-experiments) · [How runs are organized](#how-runs-are-organized) ·
[Hyperparameters](#hyperparameters) · [Method notes](#method-notes) · [Results](#results) · [Tests](#tests) ·
[Report and slides](#report-and-slides) · [Attribution](#attribution-and-references)

## Quick start

```bash
conda env create -f environment.yml
conda activate lost-in-rotation
pip install --no-deps -r requirements-escnn.txt          # required second step, explained below

python scripts/train.py +experiment=smoke_test device=cpu   # generated data, CPU, under a minute
python scripts/compare.py                                   # figures and tables -> report_artifacts/
```

Then train a real model:

```bash
python scripts/train.py dataset=eurosat model=escnn_c8 dataset.train_fraction=0.10 seed=42
```

## Repository layout

```text
lost-in-rotation/
├── configs/                  Hydra configuration; every setting lives here
│   ├── config.yaml             top-level defaults: seed, device, epochs, batch size, paths, logging
│   ├── dataset/                eurosat, resisc45, synthetic (smoke tests only)
│   ├── model/                  resnet_small, escnn_c4, escnn_c8, escnn_so2, vit_small_scratch, vit_small_pretrained
│   ├── rotation/               none, train_aug_90, train_aug_continuous, tta
│   ├── norm/ loss/ optim/      normalization, loss and optimizer options
│   ├── eval/                   standard, robustness, equivariance, cost, gradcam
│   ├── experiment/             one preset per experiment (exp1 ... exp6) and smoke_test
│   └── compare/                which runs to compare, and how, for figures and tables
├── data/                     datasets (not in git) and split files (data/splits, kept in git)
├── outputs/                  one directory per run, plus registry.csv (not in git)
├── report_artifacts/         exported figures (PNG 300 DPI, PDF) and tables (CSV, Markdown, LaTeX)
├── scripts/
│   ├── prepare_data.py         download, verify and cache datasets; create splits
│   ├── train.py                train one configuration or a sweep (--multirun)
│   ├── evaluate.py             evaluate finished runs: TTA, robustness, equivariance, cost, Grad-CAM
│   ├── compare.py              build comparison figures and tables from the registry
│   └── run_presets.sh / .ps1   run whole experiments (bash / PowerShell)
├── src/
│   ├── pipeline.py             config -> training -> evaluation -> registry
│   ├── data/                   sources and cache, nested splits, loaders, rotation and border handling
│   ├── models/                 common interface, ResNet, equivariant ResNet, ViT, norms, parameter matching
│   ├── training/               training loop, losses, optimizers, schedules
│   ├── eval/                   the five evaluation suites and the TTA predictor
│   ├── analysis/               registry, figures, tables, cross-run reports
│   └── utils/                  config validation, device handling, seeding, logging, paths
├── tests/                    unit, mathematical and end-to-end tests (CPU, offline)
├── environment.yml           Conda environment
├── requirements.txt          pip requirements
└── requirements-escnn.txt    escnn, installed separately without its compiled extras
```

## Environment setup

Python 3.12 in a fresh Conda environment, on Linux or Windows. All commands are run from the repository root.

### Why `escnn` is a separate step

`escnn` lists two compiled dependencies: `py3nj` (source only, needs a Fortran compiler) and `lie_learn` (no Windows wheels). Only its
3D rotation code uses them; this project uses planar rotations. `--no-deps` skips both, so no compiler is needed on any system, and
[`src/utils/compat.py`](src/utils/compat.py) covers the one leftover import.

### Option A: from `environment.yml`

```bash
conda env create -f environment.yml
conda activate lost-in-rotation
pip install --no-deps -r requirements-escnn.txt
```

This installs PyTorch from PyPI, which is the **CUDA build on Linux** and the **CPU build on Windows**. For the other variant, use option B.

### Option B: choose the PyTorch build yourself

```bash
conda create -n lost-in-rotation python=3.12 pip -y
conda activate lost-in-rotation
```

Install **one** PyTorch build:

```bash
# GPU (Linux or Windows). Pick the CUDA tag for your driver at https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# CPU only (Linux or Windows)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then the rest:

```bash
pip install -r requirements.txt
pip install --no-deps -r requirements-escnn.txt
```

To switch an existing environment from CPU to GPU, run `pip uninstall -y torch torchvision` and then the GPU line above.

### GPU or CPU at run time

| Setting | Effect |
|---|---|
| `device=auto` (default) | CUDA if available, otherwise CPU |
| `device=cuda` | Requires a GPU; stops with an explanation if PyTorch cannot see one |
| `device=cpu` | Forces CPU |

On CPU, mixed precision, pinned memory and GPU memory tracking switch off by themselves. Check the installation with:

```bash
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
python scripts/train.py +experiment=smoke_test device=cpu
```

## Datasets

```bash
python scripts/prepare_data.py --dataset eurosat resisc45
```

This downloads both datasets (about 90 MB and 430 MB), verifies checksums, decodes the images once into a fast cache, and writes the splits.
Training also does this on demand.

**Manual download.** If a mirror is unreachable, get the data from the [EuroSAT](https://github.com/phelber/EuroSAT) or
[RESISC45](https://doi.org/10.1109/JPROC.2017.2675998) authors and put the class folders here, then run `prepare_data.py --no-download`:

```text
data/raw/eurosat/<class_name>/*.jpg       10 class folders
data/raw/resisc45/<class_name>/*.jpg      45 class folders
```

**Splits.** 70 / 15 / 15 train / val / test, stratified by class and fixed by `dataset.split_seed`, so every model is scored on the same test
images. Training fractions are nested (1% ⊂ 5% ⊂ 10% ⊂ 25% ⊂ 50% ⊂ 75% ⊂ 100%) with at least one image per class. The subset drawn depends
on the training seed, so error bars include the luck of the draw. The split files in `data/splits/` are part of the repository, so everyone uses
the same ones; they store a fingerprint of the image list, and a mismatch is an error.

**Resolution.** Both datasets default to 64×64, EuroSAT's native size, for comparable budgets. RESISC45 is 256×256 natively; use
`dataset.image_size=128` or `224` for more detail at higher cost. The pretrained ViT upsamples the same rotated pixels to 224 inside the model.

## Running experiments

Any setting can be changed on the command line. `group=option` picks a file from `configs/`, and `group.key=value` changes one value.

```bash
# Single run on GPU
python scripts/train.py dataset=eurosat model=escnn_c8 dataset.train_fraction=0.10 device=cuda seed=42

# Single run on CPU
python scripts/train.py dataset=eurosat model=resnet_small dataset.train_fraction=0.05 device=cpu epochs=5

# Your own sweep: every combination of the comma-separated values
python scripts/train.py --multirun dataset=eurosat,resisc45 \
  model=resnet_small,escnn_c4,escnn_c8,escnn_so2,vit_small_scratch \
  dataset.train_fraction=0.01,0.05,0.1,0.25,0.5,0.75,1.0 seed=0,1,2
```

In PowerShell, write each command on one line or continue lines with a backtick instead of `\`.

### Presets

| Experiment | Command | Runs |
|---|---|---|
| 1. Data efficiency | `python scripts/train.py --multirun +experiment=exp1_data_efficiency` | 504 |
| 2. Rotation robustness | `python scripts/train.py --multirun +experiment=exp2_rotation_robustness` | 108 |
| 3. Internal equivariance | `python scripts/train.py --multirun +experiment=exp3_equivariance` | 60 |
| 4. Computational cost | `python scripts/train.py --multirun +experiment=exp4_cost` | 12 |
| 5. Grad-CAM and attention | `python scripts/train.py --multirun +experiment=exp5_gradcam` | 20 |
| 6. Hyperparameter ablation | `python scripts/train.py --multirun +experiment=exp6_ablation` | 108 |

Presets share checkpoints: after experiment 1, experiments 3, 4 and 5 train nothing new and experiment 2 only trains the 90° augmentation
runs. A preset is a starting point; any sweep line can be replaced on the command line:

```bash
# One dataset, two models, one seed
python scripts/train.py --multirun +experiment=exp1_data_efficiency dataset=eurosat model=resnet_small,escnn_c4 seed=0

# Experiment 6 with fewer norms
python scripts/train.py --multirun +experiment=exp6_ablation \
  optim.lr=1e-4,3e-4,1e-3 loss=cross_entropy,label_smoothing,focal norm=batchnorm,groupnorm
```

`bash scripts/run_presets.sh exp1 tta compare` (or `.\scripts\run_presets.ps1 -Steps exp1,tta,compare`) runs several steps in a row.

### Evaluating existing checkpoints

`evaluate.py` never retrains. Quote patterns so they reach the script unchanged.

```bash
# TTA and rotation robustness on one checkpoint
python scripts/evaluate.py --run-dir outputs/runs/<run> eval=robustness rotation=tta rotation.num_angles=8 device=auto

# Several suites on many checkpoints (f1 = 100% of the training data)
python scripts/evaluate.py --run-dir "outputs/runs/eurosat_f1_*" eval=standard,robustness,equivariance,cost,gradcam

# How much do border artifacts matter?
python scripts/evaluate.py --run-dir "outputs/runs/eurosat_f1_*" eval=robustness rotation.border_mode=inscribed_crop
```

| Suite | Measures |
|---|---|
| `standard` | Accuracy, macro-F1, top-5 (RESISC45), per-class scores, confusion matrix |
| `robustness` | Accuracy over 0–360°; mean, worst and standard deviation; label consistency with 0° and between angles; JS/KL divergence; entropy; flip rate |
| `equivariance` | Relative error and cosine similarity per layer and angle; class-token and output invariance |
| `cost` | Parameters, MACs/FLOPs, latency, throughput, peak GPU memory, exported `escnn` model, TTA cost |
| `gradcam` | Grad-CAM (all models) and attention rollout (ViT) over angles, with Pearson and soft-IoU consistency |

### Figures and tables

```bash
python scripts/compare.py --config configs/compare/default.yaml                          # everything available so far
python scripts/compare.py --config configs/compare/default.yaml filters.dataset=resisc45  # one dataset
python scripts/compare.py --config configs/compare/low_data_resisc45.yaml                 # a focused comparison
```

A comparison file lists reports; each selects runs from the registry, averages over seeds and writes figures and tables. If a series would
average over runs that differ in anything but the seed, a warning names the setting. Copy a file in `configs/compare/` to build your own.

With `eval.max_samples`, accuracy and robustness are scored on part of the test set and the registry is updated with those numbers. Use it for
quick checks, and re-run without it before reporting.

## How runs are organized

```text
outputs/
├── registry.csv                       one row per run and inference setup
└── runs/<dataset>_f<fraction>_<model>_<rotation>_<norm>_<loss>_s<seed>_<hash>/     e.g. eurosat_f0.1_escnn_c8_none_bn_ce_s42_1a2b3c4d
    ├── resolved_config.yaml             exact configuration
    ├── best.pt, last.pt                 best validation accuracy / latest epoch with optimizer state
    ├── history.csv, tensorboard/        learning curves
    ├── summary.json, run.log            parameters, timings, data statistics, log
    └── eval/<inference setup>/          results of each suite, e.g. single-reflect, tta8-prob-reflect
```

- **Same settings, same directory.** The hash covers everything that affects the weights. Repeating a command reuses the finished run
  (`overwrite=true` retrains), so an interrupted sweep can simply be started again.
- **Resume.** A run killed midway continues from `last.pt` with identical results on the same hardware.
- **Device is not part of the hash.** The registry records where each run was trained. Timings are stored per device and never mixed.
- **Learning curves:** `tensorboard --logdir outputs/runs`. Weights & Biases is optional: `pip install wandb`, then `wandb.enabled=true`.

## Hyperparameters

Defaults come from `configs/`; "Sweep" lists the values used by the presets.

### Training

| Key | Default | Sweep / options |
|---|---|---|
| `seed` | 0 | 0, 1, 2 |
| `epochs` | 50 | |
| `batch_size` / `eval_batch_size` | 128 / 256 | |
| `min_steps_per_epoch` | 50 | small subsets are repeated so 1% runs are not under-trained; 0 = off |
| `early_stopping.enabled` / `.patience` / `.min_delta` | true / 15 / 0.0 | |
| `device`, `amp` | auto, true | `auto`, `cuda`, `cpu`; AMP is off on CPU and for `escnn_so2` |
| `num_workers`, `pin_memory` | 0, true | |
| `deterministic` | true | |
| `resume`, `overwrite` | true, false | |

### Data and rotation

| Key | Default | Sweep / options |
|---|---|---|
| `dataset.train_fraction` | 1.0 | 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0 |
| `dataset.image_size` | 64 | RESISC45: 64, 128, 224 |
| `dataset.split` / `.split_seed` / `.subset_seed` | 0.70, 0.15, 0.15 / 0 / `${seed}` | |
| `rotation.train_mode` | none | `none`, `discrete_90`, `continuous` |
| `rotation.border_mode` | reflect | `zero`, `reflect`, `inscribed_crop` |
| `rotation.circular_mask` | false | black out everything outside the inscribed disc |
| `rotation.interpolation` | bilinear | `bilinear`, `bicubic`, `nearest` |
| `rotation.num_angles` (TTA) | 8 | 4, 8, 16, 36 |
| `rotation.angle_mode` (TTA) | uniform | `uniform`; `discrete_90` = 2 or 4 interpolation-free views |
| `rotation.aggregation` (TTA) | prob_mean | `prob_mean`, `logit_mean`, `majority_vote` |

### Optimization, loss, normalization

| Key | Default | Sweep / options |
|---|---|---|
| `optim.name` | adamw | `adamw`, `sgd` (lr 0.1, momentum 0.9, weight decay 5e-4) |
| `optim.lr` | 1e-3 | 1e-4, 3e-4, 1e-3 |
| `model.lr_mult` | 1.0 | 0.1 for the pretrained ViT: effective lr = `optim.lr` × `model.lr_mult` |
| `optim.weight_decay`, `optim.betas` | 0.05, (0.9, 0.999) | |
| `optim.scheduler` | cosine | `cosine` (floor `min_lr_ratio` 0.01), `step` (`step_epochs` 20, `step_gamma` 0.1), `none` |
| `optim.warmup_epochs` / `optim.grad_clip` | 5 / 1.0 | |
| `loss` | cross_entropy | `cross_entropy`, `label_smoothing` (0.1), `focal` (γ = 2) |
| `norm` | auto | see the table below; `eps` 1e-5, `momentum` 0.1, `num_groups` 8 |

| Norm | ResNet | Equivariant CNN | ViT (scratch) | ViT (pretrained) |
|---|---|---|---|---|
| `batchnorm` | default | default (`InnerBatchNorm`; SO(2): `GNormBatchNorm`) | yes | no |
| `layernorm` | yes | no | default | default |
| `groupnorm` | yes | no | yes | no |
| `instancenorm` | yes | no | no | no |

Unsupported combinations stop immediately with an explanation. A plain norm would treat the orientation channels of an equivariant feature
differently and break the symmetry, and `escnn` 1.0.11 has equivariant versions of batch normalization only. Its three variants can be compared
with `norm.equivariant_impl=inner,gnorm,iid`.

### Models

| Key | ResNet | C4 | C8 | SO(2) | ViT (scratch) | ViT (pretrained) |
|---|---|---|---|---|---|---|
| Trainable parameters | 697,706 | 728,970 | 660,640 | 708,106 | 697,066 | 21,669,514 |
| MACs per image | 109 M | 664 M | 1,833 M | 2,051 M | 49 M | 4,599 M |
| `model.width` (ViT: `dim`) | 32 | 20 fields | 10 fields | 12 fields | 96 | 384 |
| Channels per stage | 32, 64, 128 | 80, 160, 320 | 80, 160, 320 | 84, 168, 336 | 96 | 384 |
| `model.blocks` (ViT: `depth`) | 2, 2, 2 | 2, 2, 2 | 2, 2, 2 | 2, 2, 2 | 6 | 12 |
| `model.kernel_size` | 3 (fixed) | 3 | 5 | 5 | | |
| `model.downsample` | 2, 2, 2 | 2, 2, 2 | 2, 2, 2 | 2, 2, 2 | | |
| `model.max_frequency`, `.fourier_samples` | | | | 3, 16 | | |
| `model.patch_size`, heads, `.mlp_ratio` | | | | | 8, 3, 4.0 | 16, 6, 4.0 |
| Input resolution | 64 | 64 | 64 | 64 | 64 | 224 |

Parameters and MACs are for 10 classes at 64×64. Further options: `model.stem` (ResNet: `small`, `large`), `model.dropout` (0.0),
`model.drop_path` (ViT: 0.1), `model.timm_name` (`vit_tiny_patch16_224.augreg_in21k_ft_in1k` has about 5.5 M parameters).

**Matching parameter budgets.** Default widths give all from-scratch models about 0.7 M trainable parameters.
`model.target_params=300000` rescales the width of any from-scratch model to another budget. Equal parameters do not mean equal compute:
equivariant layers reuse each filter in several orientations, so they cost more MACs. Every run records both. The pretrained ViT is a
reference point outside the budget.

### Evaluation

| Key | Default |
|---|---|
| `eval.angle_step` / `eval.angles` (robustness) | 15° / none (explicit list) |
| `eval.angles` (equivariance) | 0, 15, 30, 45, 60, 90, 135, 180, 225, 270, 315 |
| `eval.mask_radius`, `eval.off_group`, `eval.max_samples` (equivariance) | 0.75, nearest, 256 |
| `eval.batch_sizes`, `eval.warmup`, `eval.iterations`, `eval.tta_multipliers` (cost) | 1 and 64, 5, 30, (4, 8, 16, 36) |
| `eval.angles`, `eval.target`, `eval.num_grid_samples`, `eval.max_samples` (gradcam) | 0, 45, 90, 135, 180, 270; label; 4; 64 |

## Method notes

Choices that affect how the results should be read.

**Border artifacts.** Rotating a square leaves empty corners, and a CNN can read the angle from them. `reflect` (default) fills them by mirroring;
`zero` leaves them black and leaks the angle most; `inscribed_crop` keeps only the central square that contains real pixels at every angle. The
crop is applied at 0° too, so zoom cannot give the angle away. Main conclusions should be checked under a second border mode.

**Exact and interpolated angles.** Multiples of 90° permute pixels and are exact. Other angles are interpolated, which blurs the image, so
results are reported separately for both groups.

**Equivariant network.** Same layout as the ResNet, with steerable convolutions from `escnn`. Down-sampling uses 2×2 average pooling, because a
strided convolution on an even grid samples asymmetrically and breaks even 90° equivariance. C8 and SO(2) use 5×5 kernels, since a 3×3 grid is
too coarse to rotate a filter by 45°. For C8 and SO(2), equivariance at angles between multiples of 90° is approximate on a pixel grid.

**Equivariance error (experiment 3).** For layer $l$ we compare $f_l(R_\theta x)$ with $\rho_l(\theta) f_l(x)$, relative to the norm of the latter,
inside a central disc. $\rho_l$ rotates the map and, for equivariant models, also transforms its channels. Channels are transformed by `escnn`; the
spatial rotation uses the same bilinear resampler for all models, because the built-in SciPy spline of `GeometricTensor.transform` would give
`escnn` models a different interpolation error. For C4 and C8 at angles outside the group, the nearest group element is used and the angle is
marked with `*`.

**Compute.** MACs are counted from the operations actually executed (`torch.utils.flop_counter`). Profilers that look up layer types report zero for
`escnn` layers. Convolutions and matrix products are counted, element-wise operations are not; FLOPs = 2 × MACs.

**Test-time augmentation.** Views are rotations of the already rotated test image, as they would be in practice, so interpolation error accumulates.

**Reproducibility.** All random generators are seeded and deterministic kernels are requested. Results repeat on the same hardware and library
versions; different GPUs or a CPU can differ slightly.

## Results

> **To be filled in after the full runs.** No results are reported yet. After the sweeps, run `python scripts/compare.py` and link the files below.

| Experiment | Figure or table in `report_artifacts/` | Main finding |
|---|---|---|
| Overview | `summary_full_data_<dataset>.md` | _pending_ |
| 1. Data efficiency | `exp1_data_efficiency_<dataset>_test_acc.png` | _pending_ |
| 1. Augmentation on top of symmetry | `exp1_all_augmented_<dataset>_test_acc.png` | _pending_ |
| 2. Learn vs. enforce vs. correct | `exp2_strategies_<dataset>_line.png`, `..._polar.png`, `..._summary.md` | _pending_ |
| 2. ViTs under rotation | `exp2_transformers_<dataset>_line.png` | _pending_ |
| 2. Number of TTA views | `exp2_tta_views_<dataset>_line.png` | _pending_ |
| 3. Internal equivariance | `exp3_equivariance_<dataset>_by_depth.png` | _pending_ |
| 4. Computational cost | `exp4_cost_<dataset>_flops.png`, `..._latency_cuda.png` | _pending_ |
| 5. Explainability | `exp5_gradcam_<dataset>_sample0.png` | _pending_ |
| 6. Ablation | `exp6_loss_...`, `exp6_norm_...`, `exp6_lr_...` | _pending_ |

## Tests

```bash
pytest                 # everything
pytest -m "not slow"   # without the end-to-end runs
```

The tests run on CPU without downloads. Beyond shapes and configuration errors, they check that splits do not overlap and fractions are nested;
that C4, C8 and SO(2) networks are equivariant to 90° rotations at every layer (relative error below 1e-3), while the ResNet and ViT are not; that
the MAC counter matches a hand calculation; that an interrupted run resumes to the same weights; and that `train.py` → `evaluate.py` →
`compare.py` works end to end.

## Report and slides

`report_artifacts/` holds everything for the Overleaf report and the presentation. Figures come as 300-DPI PNG (slides) and vector PDF (LaTeX).
Tables come as `.tex` and need `\usepackage{booktabs,graphicx}`:

```latex
\input{report_artifacts/summary_full_data_eurosat.tex}
\includegraphics[width=\linewidth]{report_artifacts/exp2_strategies_eurosat_line.pdf}
```

> **Reminder:** the Ethics Statement required by the course belongs in the final report, not in this repository.

## Attribution and references

**Written for this project:** everything in `src/`, `scripts/`, `configs/` and `tests/`, including the ResNet, the equivariant ResNet architecture,
the trainer, rotation and border handling, metrics, Grad-CAM, attention rollout and focal loss. The last three implement published methods from
their papers, without copied code.

**Development aid:** code and documentation were drafted with an AI coding assistant (Claude Code) following a specification supplied by the team.

**Used as libraries:**

| Library | Used for |
|---|---|
| [`escnn`](https://github.com/QUVA-Lab/escnn) | Steerable convolutions, equivariant nonlinearities, norms and pooling |
| [`timm`](https://github.com/huggingface/pytorch-image-models) | Vision Transformer implementation and pretrained weights |
| [PyTorch](https://pytorch.org), torchvision | Training, operation counting |
| [Hydra](https://hydra.cc) | Configuration and sweeps |
| scikit-learn, pandas, Matplotlib, seaborn | Metrics, aggregation and figures |

Dataset mirrors and checksums are those used by `torchvision.datasets.EuroSAT` and `torchgeo.datasets.RESISC45`.

**Methods and datasets**

1. T. Cohen, M. Welling. *Group Equivariant Convolutional Networks.* ICML, 2016. [arXiv:1602.07576](https://arxiv.org/abs/1602.07576)
2. M. Weiler, G. Cesa. *General E(2)-Equivariant Steerable CNNs.* NeurIPS, 2019. [arXiv:1911.08251](https://arxiv.org/abs/1911.08251)
3. G. Cesa, L. Lang, M. Weiler. *A Program to Build E(N)-Equivariant Steerable CNNs.* ICLR, 2022.
4. P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover
   Classification.* IEEE JSTARS, 2019. [arXiv:1709.00029](https://arxiv.org/abs/1709.00029)
5. G. Cheng, J. Han, X. Lu. *Remote Sensing Image Scene Classification: Benchmark and State of the Art.* Proceedings of the IEEE, 2017.
   [arXiv:1703.00121](https://arxiv.org/abs/1703.00121)
6. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
7. A. Dosovitskiy et al. *An Image is Worth 16x16 Words.* ICLR, 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
8. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV, 2017.
9. S. Abnar, W. Zuidema. *Quantifying Attention Flow in Transformers.* ACL, 2020.
10. T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV, 2017.
11. A. Steiner et al. *How to Train Your ViT? Data, Augmentation, and Regularization in Vision Transformers.* TMLR, 2022 (pretrained weights).
