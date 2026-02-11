# CrewAI Crew Training and Testing

> Train, test, and debug CrewAI agent crews through iterative execution, LLM-based evaluation, and task replay.

## Overview

### What is this?

A workflow for improving CrewAI agent performance over time. It uses CrewAI's built-in `train()`, `test()`, and `replay()` methods to run crews repeatedly, score their output quality, and debug individual tasks — forming a feedback loop that helps agents produce better results.

### Why use this?

AI agent outputs can be inconsistent. Without a structured way to measure and improve quality, you're left guessing whether configuration changes actually help. This workflow gives you:

- **Training** that captures successful execution patterns across iterations
- **Testing** that scores each task's output on a 1-10 scale using a separate evaluation LLM
- **Replay** that re-runs a single problematic task without re-executing the entire crew

### When to use this?

Use this workflow when:

- Agents produce inconsistent results that need standardization
- You want to measure quality improvement after changing agent configs, prompts, or tools
- A specific task in a crew run produced poor output and needs investigation
- You're onboarding a new crew and want to establish a performance baseline

**Example use cases:**

- Benchmarking a research + writing crew across different LLM models
- Training agents on a specific domain before deploying to production
- Debugging why a summarization task occasionally produces incomplete output
- Comparing crew performance before and after adding new tools

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or another LLM provider supported by CrewAI)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-crewaiinc-crewai-crew-training-and-testing.git
cd workflow-crewaiinc-crewai-crew-training-and-testing
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### Basic Usage

```bash
# Train the crew (3 iterations by default)
python scripts/train.py --config config/default.yaml

# Test crew performance
python scripts/test_crew.py --config config/default.yaml

# Run the full train-then-test cycle
python scripts/run_full_cycle.py --config config/default.yaml
```

---

## Project Structure

```
workflow-crewaiinc-crewai-crew-training-and-testing/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Crew, agent, task, and training/testing config
├── src/
│   ├── __init__.py
│   ├── crew/
│   │   ├── __init__.py
│   │   └── builder.py          # Build Crew from YAML config
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py          # Training execution wrapper
│   ├── testing/
│   │   ├── __init__.py
│   │   └── tester.py           # Performance testing wrapper
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── replay.py           # Task replay for debugging
│   └── utils/
│       ├── __init__.py
│       └── config_loader.py    # YAML config loading and validation
├── scripts/
│   ├── train.py                # Entry point: crew training
│   ├── test_crew.py            # Entry point: performance testing
│   ├── replay.py               # Entry point: task replay
│   └── run_full_cycle.py       # Entry point: full train + test cycle
└── examples/
    └── basic_usage.py          # Programmatic usage without YAML
```

**Why this structure?** This is an evaluation/benchmarking workflow with distinct phases (train, test, replay). Each phase has its own module under `src/`, with shared configuration and crew-building logic factored out. Entry points in `scripts/` provide CLI access to each phase independently or as a combined cycle.

---

## Configuration

All settings are defined in `config/default.yaml`. Create additional YAML files in `config/` for different experiments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `crew.process` | Execution process type | `sequential` |
| `crew.verbose` | Enable detailed execution logging | `true` |
| `crew.memory` | Enable memory subsystem for learning across iterations | `true` |
| `training.n_iterations` | Number of training iterations | `3` |
| `training.filename` | File to save trained agent data | `trained_agents_data.pkl` |
| `testing.n_iterations` | Number of test iterations | `3` |
| `testing.eval_llm` | LLM used to evaluate output quality | `gpt-4o` |

### Agent Configuration

Each agent is defined with a role, goal, and backstory:

```yaml
agents:
  researcher:
    role: "Senior Research Analyst"
    goal: "Conduct thorough research and provide detailed findings"
    backstory: "You are an experienced research analyst..."
    llm: "gpt-4o-mini"
```

### Task Configuration

Tasks reference agents by name and support `{variable}` interpolation:

```yaml
tasks:
  research_task:
    description: "Research the topic: {topic}."
    expected_output: "A detailed research report..."
    agent: "researcher"
```

---

## Detailed Usage

### Step 1: Training

Training runs the crew multiple times with human feedback enabled. After each task, you'll be prompted to provide feedback on the output quality.

```bash
python scripts/train.py --config config/default.yaml --iterations 5

# Override the topic
python scripts/train.py --config config/default.yaml --topic "quantum computing"
```

Training data is saved to a pickle file (default: `trained_agents_data.pkl`) that agents can reference in future runs.

### Step 2: Performance Testing

Testing runs the crew and uses a separate evaluation LLM to score each task's output on a 1-10 scale. Results are displayed as a table:

```bash
python scripts/test_crew.py --config config/default.yaml --iterations 5 --eval-llm gpt-4o
```

Example output:

```
                    Tasks Scores
                (1-10 Higher is better)
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃ Tasks/Crew/Agents   ┃ Run 1 ┃ Run 2 ┃ Run 3 ┃ Avg. Total ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│ Task 1              │ 9.0   │ 8.0   │ 9.0   │ 8.7        │
│ Task 2              │ 8.0   │ 9.0   │ 8.0   │ 8.3        │
│ Crew                │ 8.5   │ 8.5   │ 8.5   │ 8.5        │
│ Execution Time (s)  │ 45    │ 52    │ 48    │ 48         │
└─────────────────────┴───────┴───────┴───────┴────────────┘
```

### Step 3: Task Replay

If a specific task produced poor output, replay it without re-running the entire crew:

```bash
python scripts/replay.py --config config/default.yaml --task-id <TASK_ID>
```

Task IDs are logged during crew execution. Look for them in the verbose output of training or testing runs.

### Step 4: Full Cycle

Run training followed by testing in one command:

```bash
python scripts/run_full_cycle.py --config config/default.yaml
```

### Advanced Options

All scripts support `--help` for full argument documentation:

```bash
python scripts/train.py --help
python scripts/test_crew.py --help
python scripts/replay.py --help
python scripts/run_full_cycle.py --help
```

**Environment variables:**

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for OpenAI models |
| `OPENAI_MODEL_NAME` | Default model override for CrewAI |

---

## Iterative Improvement Tips

1. **Focus on the lowest-scoring tasks first** — improvements there have the biggest impact on overall crew quality.
2. **Small changes to agent backstory** can significantly affect output quality. Try being more specific about the agent's expertise.
3. **Adding tools** often improves factual accuracy more than prompt changes alone.
4. **Document each iteration's configuration and scores** so you can track what changes had the most impact.
5. **Use different eval LLMs** to cross-validate scores — a single evaluator may have blind spots.

---

## References

- [CrewAI Documentation](https://docs.crewai.com)
- [CrewAI GitHub Repository](https://github.com/crewAIInc/crewAI)
- [CrewAI Training Guide](https://docs.crewai.com/concepts/training)
- [CrewAI Testing Guide](https://docs.crewai.com/concepts/testing)

---

## License

MIT
