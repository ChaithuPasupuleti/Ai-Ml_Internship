"""CrewAI layer: a researcher agent and a writer agent."""
from crewai import LLM, Agent, Crew, Process, Task

from research import build_store

llm = LLM(model="ollama/qwen-cpu", base_url="http://localhost:11434", temperature=0)


def run_crew(question: str, contexts: list[str]) -> str:
    """Let two agents turn the retrieved text into an answer."""
    context = "\n\n".join(contexts)

    researcher = Agent(
        role="Researcher",
        goal="Pick out the facts that answer the question",
        backstory="You only use the text you are given.",
        llm=llm,
    )
    writer = Agent(
        role="Writer",
        goal="Write a short, clear answer",
        backstory="You never add facts of your own.",
        llm=llm,
    )

    research_task = Task(
        description=f"Question: {question}\n\nText:\n{context}\n\nList the relevant facts.",
        expected_output="A short list of facts",
        agent=researcher,
    )
    write_task = Task(
        description=(
            f"Using the facts, answer this question: {question} "
            "Repeat only what the facts say. Add no other details."
        ),
        expected_output="Exactly one short sentence",
        agent=writer,
        context=[research_task],
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,
    )
    return str(crew.kickoff())


if __name__ == "__main__":
    store = build_store()
    question = input("Ask a question: ")
    found = store.similarity_search(question, k=3)
    print("\nAnswer:", run_crew(question, [d.page_content for d in found]))