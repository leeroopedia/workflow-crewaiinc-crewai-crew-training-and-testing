"""
Build a Crew from YAML configuration.

Reads agent and task definitions from the config and assembles them into
a fully configured Crew instance ready for training, testing, or replay.
"""

import logging
from typing import Any

from crewai import Agent, Crew, Process, Task

logger = logging.getLogger(__name__)


def _build_agents(agent_configs: dict[str, Any]) -> dict[str, Agent]:
    """Create Agent instances from configuration.

    Args:
        agent_configs: Mapping of agent name to agent parameters.

    Returns:
        Mapping of agent name to Agent instance.
    """
    agents: dict[str, Agent] = {}
    for name, cfg in agent_configs.items():
        agent = Agent(
            role=cfg["role"],
            goal=cfg["goal"],
            backstory=cfg["backstory"],
            llm=cfg.get("llm"),
            verbose=cfg.get("verbose", False),
            allow_delegation=cfg.get("allow_delegation", False),
        )
        agents[name] = agent
        logger.info("Created agent: %s (role=%s)", name, cfg["role"])
    return agents


def _build_tasks(
    task_configs: dict[str, Any],
    agents: dict[str, Agent],
) -> list[Task]:
    """Create Task instances from configuration.

    Args:
        task_configs: Mapping of task name to task parameters.
        agents: Mapping of agent name to Agent instance.

    Returns:
        Ordered list of Task instances.
    """
    tasks: list[Task] = []
    for name, cfg in task_configs.items():
        agent_name = cfg.get("agent")
        agent = agents.get(agent_name) if agent_name else None
        if agent_name and agent is None:
            raise ValueError(
                f"Task '{name}' references unknown agent '{agent_name}'. "
                f"Available agents: {list(agents.keys())}"
            )

        task = Task(
            description=cfg["description"],
            expected_output=cfg["expected_output"],
            agent=agent,
        )
        tasks.append(task)
        logger.info("Created task: %s (agent=%s)", name, agent_name or "unassigned")
    return tasks


def build_crew_from_config(config: dict[str, Any]) -> Crew:
    """Build a Crew from a parsed YAML configuration dictionary.

    Args:
        config: Parsed configuration with 'crew', 'agents', and 'tasks' sections.

    Returns:
        Fully configured Crew instance.

    Example:
        >>> import yaml
        >>> with open("config/default.yaml") as f:
        ...     config = yaml.safe_load(f)
        >>> crew = build_crew_from_config(config)
    """
    crew_cfg = config.get("crew", {})
    agent_configs = config.get("agents", {})
    task_configs = config.get("tasks", {})

    if not agent_configs:
        raise ValueError("Configuration must define at least one agent.")
    if not task_configs:
        raise ValueError("Configuration must define at least one task.")

    agents = _build_agents(agent_configs)
    tasks = _build_tasks(task_configs, agents)

    process_str = crew_cfg.get("process", "sequential")
    process = Process.hierarchical if process_str == "hierarchical" else Process.sequential

    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=process,
        verbose=crew_cfg.get("verbose", False),
        memory=crew_cfg.get("memory", False),
        cache=crew_cfg.get("cache", True),
        name=crew_cfg.get("name", "crew"),
    )
    logger.info(
        "Assembled crew '%s' with %d agents and %d tasks (process=%s)",
        crew.name,
        len(crew.agents),
        len(crew.tasks),
        process_str,
    )
    return crew
