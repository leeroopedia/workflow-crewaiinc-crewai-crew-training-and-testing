#!/usr/bin/env python3
"""
Train a CrewAI crew through iterative execution with human feedback.

Runs the crew multiple times, collecting feedback on each iteration.
Successful execution patterns are persisted for agents to reference
in future runs.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --iterations 5
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crew.builder import build_crew_from_config
from src.training.trainer import run_training
from src.utils.config_loader import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Number of training iterations (overrides config value)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename for trained data (overrides config value)",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Topic input for the crew (overrides config value)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    crew = build_crew_from_config(config)

    training_cfg = config.get("training", {})
    n_iterations = args.iterations or training_cfg.get("n_iterations", 3)
    filename = args.output or training_cfg.get("filename", "trained_agents_data.pkl")
    inputs = training_cfg.get("inputs", {})
    if args.topic:
        inputs["topic"] = args.topic

    logger.info("=" * 60)
    logger.info("CrewAI Training")
    logger.info("=" * 60)
    logger.info("Iterations: %d", n_iterations)
    logger.info("Output file: %s", filename)
    logger.info("Inputs: %s", inputs)
    logger.info("=" * 60)

    run_training(crew, n_iterations=n_iterations, filename=filename, inputs=inputs)


if __name__ == "__main__":
    main()
