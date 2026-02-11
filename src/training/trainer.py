"""
Execute crew training iterations.

Training runs the crew multiple times, collecting human feedback on each
iteration. Successful execution patterns are persisted to a pickle file
so agents can reference them in future runs.
"""

import logging
from typing import Any

from crewai import Crew

logger = logging.getLogger(__name__)


def run_training(
    crew: Crew,
    n_iterations: int,
    filename: str,
    inputs: dict[str, Any] | None = None,
) -> None:
    """Run crew training for the specified number of iterations.

    During training:
    - All tasks have ``human_input=True`` enabled, so users provide feedback
      after each task completes.
    - Agent delegation is disabled to isolate individual agent performance.
    - Execution patterns are saved to ``filename`` for future reference.

    Args:
        crew: The Crew instance to train.
        n_iterations: Number of training iterations to run.
        filename: Path to save trained agent data (pickle format).
        inputs: Optional input dictionary for task variable interpolation.

    Example:
        >>> run_training(crew, n_iterations=3, filename="trained.pkl",
        ...              inputs={"topic": "AI agents"})
    """
    inputs = inputs or {}
    logger.info(
        "Starting training: %d iterations, output=%s", n_iterations, filename
    )
    logger.info("Training inputs: %s", inputs)
    logger.info(
        "Note: human_input will be enabled on all tasks during training. "
        "You will be prompted for feedback after each task completion."
    )

    crew.train(n_iterations=n_iterations, filename=filename, inputs=inputs)

    logger.info("Training complete. Trained data saved to: %s", filename)
