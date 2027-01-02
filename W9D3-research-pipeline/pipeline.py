"""W9D3: Researcher -> Writer -> Reviewer, with optional web search."""
import re
import sys
import time
from pathlib import Path

from crewai import LLM, Agent, Crew, Process, Task
from ddgs import DDGS

HERE = Path(__file__).parent
TOPIC = "How is AI used in loan approval in India?"
llm = LLM(model="ollama/qwen-cpu", base_url="http://localhost:11434", temperature=0)


def search(query: str) -> list[dict]:
    """Search the web, trying up to 3 times."""
    for attempt in range(1, 4):
        try:
            return DDGS().text(query, max_results=5)
        except Exception as error:
            print(f"SEARCH ERROR (try {attempt}): {error}")
            time.sleep(5)
    raise SystemExit("Search failed. Wait a few minutes and run again.")


def make_agent(role: str, goal: str, backstory: str) -> Agent:
    """Create an agent that uses the local model."""
    return Agent(role=role, goal=goal, backstory=backstory, llm=llm)


def build_crew(notes: str) -> Crew:
    """Build the three agents and their tasks, using web notes if given."""
    researcher = make_agent("Researcher", "Find key facts", "You are a careful analyst.")
    writer = make_agent("Writer", "Write clearly", "You add no new facts.")
    reviewer = make_agent("Reviewer", "Remove weak claims", "You are a strict editor.")

    source = f"Use only these web results:\n{notes}" if notes else "Use what you know."
    research = Task(
        description=f"List 5 facts about: {TOPIC}\n{source}\nDo not write links.",
        expected_output="5 short bullet points",
        agent=researcher,
    )
    write = Task(
        description=f"Write about 120 words on: {TOPIC} Use only the research facts.",
        expected_output="One short summary without links",
        agent=writer,
        context=[research],
    )
    review = Task(
        description="Remove any claim the research facts do not support. No links.",
        expected_output="The corrected summary",
        agent=reviewer,
        context=[research, write],
    )
    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research, write, review],
        process=Process.sequential,
    )


def main() -> None:
    """Run the crew. Add --search to use web results."""
    use_search = "--search" in sys.argv
    results = search(TOPIC) if use_search else []
    notes = "\n".join(f"- {r['title']}: {r['body']}" for r in results)
    print(f"Web results used: {len(results)}")

    answer = str(build_crew(notes).kickoff())
    answer = re.sub(r"\[[^\]]*\]\([^)]*\)|https?://\S+", "", answer)
    if results:
        answer += "\n\nSearch sources:\n" + "\n".join(r["href"] for r in results)

    name = "output_with_search.txt" if use_search else "output_no_search.txt"
    (HERE / name).write_text(answer, encoding="utf-8")
    print("\nFINAL ANSWER:\n", answer)


if __name__ == "__main__":
    main()