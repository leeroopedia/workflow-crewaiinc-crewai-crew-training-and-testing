#!/usr/bin/env python3
"""
Run the full train-then-test improvement cycle.

Executes training iterations followed by performance testing,
demonstrating the complete feedback loop for crew improvement.

Usage:
    python scripts/run_full_cycle.py --config config/default.yaml
    python scripts/run_full_cycle.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crew.builder import build_crew_from_config
from src.testing.tester import run_testing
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
        "--train-iterations",
        type=int,
        default=None,
        help="Number of training iterations (overrides config value)",
    )
    parser.add_argument(
        "--test-iterations",
        type=int,
        default=None,
        help="Number of test iterations (overrides config value)",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Topic input for the crew (overrides config value)",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    training_cfg = config.get("training", {})
    testing_cfg = config.get("testing", {})

    train_iterations = args.train_iterations or training_cfg.get("n_iterations", 3)
    test_iterations = args.test_iterations or testing_cfg.get("n_iterations", 3)
    filename = training_cfg.get("filename", "trained_agents_data.pkl")
    eval_llm = testing_cfg.get("eval_llm", "gpt-4o")
    inputs = training_cfg.get("inputs", {})
    if args.topic:
        inputs["topic"] = args.topic

    # --- Phase 1: Training ---
    logger.info("=" * 60)
    logger.info("PHASE 1: Training (%d iterations)", train_iterations)
    logger.info("=" * 60)

    train_crew = build_crew_from_config(config)
    run_training(
        train_crew,
        n_iterations=train_iterations,
        filename=filename,
        inputs=inputs,
    )

    # --- Phase 2: Performance Testing ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("PHASE 2: Performance Testing (%d iterations)", test_iterations)
    logger.info("=" * 60)

    test_crew = build_crew_from_config(config)
    run_testing(
        test_crew,
        n_iterations=test_iterations,
        eval_llm=eval_llm,
        inputs=inputs,
    )

    logger.info("")
    logger.info("=" * 60)
    logger.info("Full training-testing cycle complete.")
    logger.info("Review the scores above to identify improvement areas.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
