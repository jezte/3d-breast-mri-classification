from __future__ import annotations

import argparse

from mri_classification.config import load_config
from mri_classification.pipeline import run_stage


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the breast MRI radiomics pipeline."
    )

    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration.",
    )

    parser.add_argument(
        "--stage",
        choices=("prepare", "features", "split", "train", "evaluate", "all"),
        default="all",
        help="Pipeline stage to execute.",
    )

    args = parser.parse_args()

    config = load_config(args.config)
    run_stage(config, args.stage)


if __name__ == "__main__":
    main()
