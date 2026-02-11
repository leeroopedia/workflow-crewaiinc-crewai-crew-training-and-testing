"""
Execute crew performance testing.

Testing runs the crew multiple times and uses an evaluation LLM to score
the quality of each task output on a 1-10 scale. Results are displayed
as a summary table showing per-task scores, averages, and execution times.
"""

import logging
from typing import Any

from crewai import Crew

logger = logging.getLogger(__name__)


def run_testing(
    crew: Crew,
    n_iterations: int,
    eval_llm: str,
    inputs: dict[str, Any] | None = None,
) -> None:
    """Run crew performance testing with LLM-based evaluation.

    Each iteration executes the full crew workflow, then the evaluation LLM
    scores each task's output quality. Results are aggregated into a summary
    table printed to the console via ``rich``.

    Args:
        crew: The Crew instance to test.
        n_iterations: Number of test iterations to run.
        eval_llm: Model identifier for the evaluation LLM (e.g. "gpt-4o").
        inputs: Optional input dictionary for task variable interpolation.

    Example:
        >>> run_testing(crew, n_iterations=3, eval_llm="gpt-4o",
        ...             inputs={"topic": "AI agents"})
    """
    inputs = inputs or {}
    logger.info(
        "Starting performance testing: %d iterations, eval_llm=%s",
        n_iterations,
        eval_llm,
    )
    logger.info("Test inputs: %s", inputs)

    crew.test(n_iterations=n_iterations, eval_llm=eval_llm, inputs=inputs)

    logger.info("Performance testing complete. See table above for results.")
