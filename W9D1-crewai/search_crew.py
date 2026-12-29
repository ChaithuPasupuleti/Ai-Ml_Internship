"""W9D1: the same crew, with a web search tool for the Researcher."""
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS

from research_crew import TOPIC, llm, reviewer, writer

HERE = Path(__file__).parent


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web and return titles, links and short snippets."""
    print(f"\nSEARCHING: {query}")
    results = DDGS().text(query, max_results=5)
    text = "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)
    (HERE / "sources.txt").write_text(text, encoding="utf-8")
    return text


researcher = Agent(
    role="Researcher",
    goal="Find facts on the web",
    backstory="You always use web_search and never answer from memory.",
    tools=[web_search],
    llm=llm,
)

research_task = Task(
    description=f"Use the web_search tool, then list 5 facts about: {TOPIC}",
    expected_output="5 bullet points, each with its source link",
    agent=researcher,
)
write_task = Task(
    description=f"Write a summary about: {TOPIC}. Use only the research facts.",
    expected_output="About 120 words, followed by the source links",
    agent=writer,
    context=[research_task],
)
review_task = Task(
    description="Remove any statement the research facts do not support. Keep the links.",
    expected_output="The final corrected summary with source links",
    agent=reviewer,
    context=[research_task, write_task],
)

crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, write_task, review_task],
    process=Process.sequential,
)

result = str(crew.kickoff())
(HERE / "output_with_search.txt").write_text(result, encoding="utf-8")
print("\nFINAL ANSWER:\n", result)