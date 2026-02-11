"""
Replay specific tasks from previous crew executions.

Replay re-executes a specific task (and all subsequent tasks) from a
previous run, using stored outputs for preceding tasks as context. This
enables targeted debugging of individual steps without re-running the
entire crew.
"""

import logging
from typing import Any

from crewai import Crew

logger = logging.getLogger(__name__)


def run_replay(
    crew: Crew,
    task_id: str,
    inputs: dict[str, Any] | None = None,
) -> str:
    """Replay crew execution starting from a specific task.

    The replay loads stored outputs from a previous run for all tasks
    preceding ``task_id``, then re-executes from that task onward.

    Args:
        crew: The Crew instance to replay.
        task_id: ID of the task to replay from (obtained from previous
            execution logs).
        inputs: Optional input dictionary. If not provided, the original
            inputs from the stored execution are used.

    Returns:
        The raw output string from the replayed execution.

    Example:
        >>> result = run_replay(crew, task_id="abc123",
        ...                     inputs={"topic": "AI agents"})
        >>> print(result)
    """
    logger.info("Replaying from task_id=%s", task_id)
    if inputs:
        logger.info("Replay inputs: %s", inputs)
    else:
        logger.info("Using original inputs from stored execution")

    result = crew.replay(task_id=task_id, inputs=inputs)

    logger.info("Replay complete.")
    logger.info("Raw output:\n%s", result.raw[:500] if result.raw else "(empty)")
    return result.raw
