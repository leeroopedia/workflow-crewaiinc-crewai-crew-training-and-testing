#!/usr/bin/env python3
"""
Replay a specific task from a previous CrewAI crew execution.

Re-executes from the specified task onward, using stored outputs
for preceding tasks as context. Useful for debugging a single
problematic task without re-running the entire crew.

Usage:
    python scripts/replay.py --config config/default.yaml --task-id <TASK_ID>
    python scripts/replay.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crew.builder import build_crew_from_config
from src.evaluation.replay import run_replay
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
        "--task-id",
        type=str,
        required=True,
        help="ID of the task to replay from (found in previous execution logs)",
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

    replay_cfg = config.get("replay", {})
    inputs = replay_cfg.get("inputs", {})
    if args.topic:
        inputs["topic"] = args.topic

    logger.info("=" * 60)
    logger.info("CrewAI Task Replay")
    logger.info("=" * 60)
    logger.info("Task ID: %s", args.task_id)
    logger.info("Inputs: %s", inputs)
    logger.info("=" * 60)

    result = run_replay(crew, task_id=args.task_id, inputs=inputs or None)
    print("\n" + "=" * 60)
    print("REPLAY OUTPUT")
    print("=" * 60)
    print(result)


if __name__ == "__main__":
    main()
