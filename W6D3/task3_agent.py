import re
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_classic.agents import create_react_agent, AgentExecutor

llm = OllamaLLM(model="qwen2.5:3b", num_gpu=0, temperature=0)


def clean(text: str) -> str:
    text = text.strip().split("\n")[0].strip()
    # remove prefixes like expression=  or  query=
    if "=" in text and text.split("=")[0].strip().isidentifier():
        text = text.split("=", 1)[1].strip()
    return text.strip("\"' ")


def web_search_stub(query: str) -> str:
    query = clean(query)
    return "Python was created by Guido van Rossum in 1991."


def calculator(expression: str) -> str:
    try:
        expression = clean(expression)
        expression = re.sub(r"[^0-9+\-*/(). ]", "", expression)
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"


tools = [
    Tool(
        name="WebSearch",
        func=web_search_stub,
        description="Search the web for facts. Input is only the search text.",
    ),
    Tool(
        name="Calculator",
        func=calculator,
        description="Do math. Input is only the expression, like 25*4+10",
    ),
]

template = """Answer the following question. You have access to these tools:

{tools}

Use exactly this format:

Question: the input question you must answer
Thought: think about what to do
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Thought: I now know the final answer
Final Answer: the final answer to the original question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(template)

agent = create_react_agent(
    llm, tools, prompt, stop_sequence=["\nObservation", "\nQuestion:"]
)

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=6,
)

tasks = [
    "What is 25 * 4 + 10?",
    "Who created Python and in which year?",
    "Search who created Python, then calculate 2026 minus the year it was created.",
]

for i, task in enumerate(tasks, 1):
    print(f"\n=========== Task {i}: {task} ===========")
    result = executor.invoke({"input": task})
    print("FINAL ANSWER:", result["output"])