"""Build comparison figures and tables from the run registry.

    python scripts/compare.py --config configs/compare/default.yaml
    python scripts/compare.py --config configs/compare/default.yaml output_dir=report_artifacts/draft "formats=[png]"
"""

import argparse

import _bootstrap  # noqa: F401  (must come first)
from omegaconf import OmegaConf

from src.analysis.registry import load_registry
from src.analysis.reports import run_reports
from src.utils.logging import get_logger
from src.utils.paths import portable_path, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/compare/default.yaml", help="comparison spec (YAML)")
    parser.add_argument("overrides", nargs="*", metavar="key=value", help="e.g. filters.dataset=resisc45 dpi=150")
    args = parser.parse_args()
    spec = OmegaConf.merge(OmegaConf.load(resolve_path(args.config)), OmegaConf.from_dotlist(args.overrides))
    spec = OmegaConf.to_container(spec, resolve=True)
    written = run_reports(spec, load_registry(resolve_path(spec["registry"])))
    get_logger().info("Wrote %d files to %s", len(written), portable_path(resolve_path(spec["output_dir"])))


if __name__ == "__main__":
    main()
