"""Train one configuration, or a sweep with ``--multirun``. Finished runs are reused, not repeated.

    python scripts/train.py dataset=eurosat model=escnn_c8 dataset.train_fraction=0.10 device=cuda seed=42
    python scripts/train.py --multirun +experiment=exp1_data_efficiency
"""

import _bootstrap  # noqa: F401  (must come first)
import hydra
from omegaconf import DictConfig

from src.pipeline import train_run


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    train_run(cfg)


if __name__ == "__main__":
    main()
