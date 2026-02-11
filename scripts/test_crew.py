#!/usr/bin/env python3
"""
Test a CrewAI crew's performance with LLM-based evaluation.

Runs the crew multiple times and uses an evaluation LLM to score
each task's output quality on a 1-10 scale. Results are displayed
as a summary table.

Usage:
    python scripts/test_crew.py --config config/default.yaml
    python scripts/test_crew.py --config config/default.yaml --iterations 5 --eval-llm gpt-4o
    python scripts/test_crew.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crew.builder import build_crew_from_config
from src.testing.tester import run_testing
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
        help="Number of test iterations (overrides config value)",
    )
    parser.add_argument(
        "--eval-llm",
        type=str,
        default=None,
        help="Evaluation LLM model identifier (overrides config value)",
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

    testing_cfg = config.get("testing", {})
    n_iterations = args.iterations or testing_cfg.get("n_iterations", 3)
    eval_llm = args.eval_llm or testing_cfg.get("eval_llm", "gpt-4o")
    inputs = testing_cfg.get("inputs", {})
    if args.topic:
        inputs["topic"] = args.topic

    logger.info("=" * 60)
    logger.info("CrewAI Performance Testing")
    logger.info("=" * 60)
    logger.info("Iterations: %d", n_iterations)
    logger.info("Eval LLM: %s", eval_llm)
    logger.info("Inputs: %s", inputs)
    logger.info("=" * 60)

    run_testing(crew, n_iterations=n_iterations, eval_llm=eval_llm, inputs=inputs)


if __name__ == "__main__":
    main()
