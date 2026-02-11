#!/usr/bin/env python3
"""
Basic example: Build a crew programmatically and run training + testing.

This example shows how to use the CrewAI training and testing APIs
directly in Python code, without relying on YAML configuration.

Prerequisites:
    - pip install crewai
    - Set OPENAI_API_KEY in your environment
"""

from crewai import Agent, Crew, Process, Task


def main() -> None:
    # --- Step 1: Define Agents ---
    researcher = Agent(
        role="Senior Research Analyst",
        goal="Conduct thorough research and provide detailed findings",
        backstory=(
            "You are an experienced research analyst who excels at finding "
            "and synthesizing information from multiple perspectives."
        ),
        llm="gpt-4o-mini",
        verbose=True,
        allow_delegation=False,
    )

    writer = Agent(
        role="Content Writer",
        goal="Transform research into clear, engaging written content",
        backstory=(
            "You are a skilled writer who turns complex research into "
            "accessible, well-structured content for a general audience."
        ),
        llm="gpt-4o-mini",
        verbose=True,
        allow_delegation=False,
    )

    # --- Step 2: Define Tasks ---
    research_task = Task(
        description=(
            "Research the topic: {topic}. "
            "Provide a comprehensive analysis including key facts "
            "and recent developments."
        ),
        expected_output=(
            "A detailed research report with key findings "
            "and supporting evidence."
        ),
        agent=researcher,
    )

    writing_task = Task(
        description=(
            "Using the research findings, write a well-structured "
            "article about {topic}."
        ),
        expected_output=(
            "A polished article of 500-800 words with introduction, "
            "body, and conclusion."
        ),
        agent=writer,
    )

    # --- Step 3: Assemble Crew ---
    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        process=Process.sequential,
        verbose=True,
        memory=True,
    )

    inputs = {"topic": "The impact of AI agents on software development"}

    # --- Step 4: Train the crew ---
    # Training runs the crew N times with human_input enabled.
    # You'll be prompted for feedback after each task.
    print("=" * 60)
    print("TRAINING (2 iterations)")
    print("=" * 60)
    crew.train(
        n_iterations=2,
        filename="trained_agents_data.pkl",
        inputs=inputs,
    )

    # --- Step 5: Test the crew ---
    # Testing runs the crew N times and scores output quality.
    print("\n" + "=" * 60)
    print("PERFORMANCE TESTING (2 iterations)")
    print("=" * 60)
    crew.test(
        n_iterations=2,
        eval_llm="gpt-4o",
        inputs=inputs,
    )

    # --- Step 6: Replay a task (if you have a task_id) ---
    # Uncomment the following to replay a specific task:
    # result = crew.replay(task_id="<TASK_ID_FROM_LOGS>", inputs=inputs)
    # print(result.raw)


if __name__ == "__main__":
    main()
