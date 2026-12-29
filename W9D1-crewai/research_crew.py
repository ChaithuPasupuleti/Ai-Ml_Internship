"""W9D1: a CrewAI research crew with a Researcher, Writer and Reviewer."""
from pathlib import Path

from crewai import LLM, Agent, Crew, Process, Task

TOPIC = "How is AI used in loan approval in India?"

llm = LLM(model="ollama/qwen-cpu", base_url="http://localhost:11434", temperature=0)

researcher = Agent(
    role="Researcher",
    goal="Find the key facts about the topic",
    backstory="You are a careful analyst who says when you are unsure.",
    llm=llm,
)
writer = Agent(
    role="Writer",
    goal="Turn the facts into a clear summary",
    backstory="You write simple English and add no new facts.",
    llm=llm,
)
reviewer = Agent(
    role="Reviewer",
    goal="Check the summary and fix unsupported or unclear statements",
    backstory="You are a strict editor.",
    llm=llm,
)

research_task = Task(
    description=f"List 5 key facts about this topic: {TOPIC}",
    expected_output="5 short bullet points",
    agent=researcher,
)
write_task = Task(
    description=f"Write a summary about: {TOPIC}. Use only the research facts.",
    expected_output="A summary of about 120 words",
    agent=writer,
    context=[research_task],
)
review_task = Task(
    description="Compare the summary with the facts and correct any problems.",
    expected_output="The final corrected summary",
    agent=reviewer,
    context=[research_task, write_task],
)

crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, write_task, review_task],
    process=Process.sequential,
)

if __name__ == "__main__":
    result = str(crew.kickoff())
    Path(__file__).with_name("output_no_search.txt").write_text(result, encoding="utf-8")
    print("\nFINAL ANSWER:\n", result)