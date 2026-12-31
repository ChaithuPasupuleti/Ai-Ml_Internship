"""W9D2: CrewAI crew with web search and code execution tools."""
import subprocess
import sys
from pathlib import Path

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS

HERE = Path(__file__).parent
TOPIC = "How is AI used in loan approval in India?"
llm = LLM(model="ollama/qwen-cpu", base_url="http://localhost:11434", temperature=0)


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web and return titles, links and snippets."""
    print(f"\nSEARCHING: {query}")
    results = DDGS().text(query, max_results=5)
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)


@tool("run_python")
def run_python(code: str) -> str:
    """Run short Python code and return what it prints. Use print() for results."""
    print(f"\nCODE TO RUN:\n{code}\n")
    if input("Run this code? (y/n): ").strip().lower() != "y":
        return "The user did not allow this code to run."
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
        )
    except subprocess.TimeoutExpired:
        return "Error: the code took too long."
    output = done.stdout or done.stderr or "No output. Use print()."
    print(f"CODE OUTPUT: {output}")
    (HERE / "code_run.txt").write_text(f"{code}\n\n# Output:\n{output}", encoding="utf-8")
    return output


researcher = Agent(
    role="Researcher",
    goal="Find facts on the web",
    backstory="You always use web_search and never answer from memory.",
    tools=[web_search],
    llm=llm,
)
writer = Agent(
    role="Writer",
    goal="Write a clear summary",
    backstory="You add no new facts.",
    llm=llm,
)
reviewer = Agent(
    role="Reviewer",
    goal="Check the summary and calculate with code",
    backstory="You never calculate in your head. You always use run_python.",
    tools=[run_python],
    llm=llm,
)

research_task = Task(
    description=f"Use web_search, then list 5 facts about: {TOPIC}",
    expected_output="5 bullet points with source links",
    agent=researcher,
)
write_task = Task(
    description="Write a 100 word summary using only the research facts.",
    expected_output="A summary with source links",
    agent=writer,
    context=[research_task],
)
review_task = Task(
    description=(
        "First, use run_python to calculate the monthly EMI for a loan of 500000 "
        "at 10 percent yearly interest for 60 months. Then remove unsupported "
        "statements from the summary and add the EMI as an example."
    ),
    expected_output="The corrected summary, links and the EMI example",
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
    (HERE / "output.txt").write_text(result, encoding="utf-8")
    print("\nFINAL ANSWER:\n", result)