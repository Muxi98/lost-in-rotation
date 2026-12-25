#!/usr/bin/env bash
# Run the preset sweeps for Experiments 1-6, then build all figures and tables.
#
#   bash scripts/run_presets.sh              # everything
#   bash scripts/run_presets.sh exp1 exp4    # selected steps
#   DEVICE=cpu bash scripts/run_presets.sh smoke
#
# Interrupted sweeps can simply be started again: finished runs are skipped.
# Windows PowerShell: use scripts/run_presets.ps1 with the same step names.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-auto}"

sweep() { python scripts/train.py --multirun "+experiment=$1" "device=$DEVICE"; }

run_step() {
  echo "=== $1 ==="
  case "$1" in
    data)    python scripts/prepare_data.py --dataset eurosat resisc45 ;;
    smoke)   python scripts/train.py +experiment=smoke_test "device=$DEVICE" ;;
    exp1)    sweep exp1_data_efficiency ;;
    exp2)    sweep exp2_rotation_robustness ;;
    tta)     # Test-time correction on the full-data baseline checkpoints; no training involved
             for n in 4 8 16 36; do
               python scripts/evaluate.py --run-dir "outputs/runs/*_f1_resnet_small_none_bn_ce_*" \
                 eval=standard,robustness,cost rotation=tta "rotation.num_angles=$n" "device=$DEVICE"
             done ;;
    exp3)    sweep exp3_equivariance ;;
    exp4)    sweep exp4_cost ;;
    exp5)    sweep exp5_gradcam ;;
    exp6)    sweep exp6_ablation ;;
    compare) python scripts/compare.py --config configs/compare/default.yaml ;;
    *) echo "Unknown step: $1 (use data smoke exp1 exp2 tta exp3 exp4 exp5 exp6 compare)"; exit 1 ;;
  esac
}

if [ $# -eq 0 ]; then set -- data exp1 exp2 tta exp3 exp4 exp5 exp6 compare; fi
for step in "$@"; do run_step "$step"; done
