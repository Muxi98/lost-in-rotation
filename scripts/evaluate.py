"""Evaluate finished runs without retraining.

    python scripts/evaluate.py --run-dir <path> eval=robustness rotation=tta rotation.num_angles=8 device=auto
    python scripts/evaluate.py --run-dir "outputs/runs/eurosat_*" eval=equivariance,cost,gradcam
"""

import argparse

import _bootstrap  # noqa: F401  (must come first)

from src.pipeline import evaluate_run, find_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", action="append", required=True, metavar="PATH",
                        help="run directory or quoted glob pattern; may be given several times")
    parser.add_argument("overrides", nargs="*", metavar="key=value",
                        help="eval=<suite>[,<suite>], rotation=<option>, rotation.*, eval.*, device, amp, ...")
    args = parser.parse_args()
    for run_dir in find_runs(args.run_dir):
        evaluate_run(run_dir, args.overrides)


if __name__ == "__main__":
    main()
