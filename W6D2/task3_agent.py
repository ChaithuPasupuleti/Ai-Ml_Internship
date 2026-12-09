from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_ollama import ChatOllama


@tool
def web_search(query: str) -> str:
    """Search the web for information (stub)."""
    return f"[stub result] Top result for '{query}': LangChain is a framework for building LLM apps."


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression such as '12 * 34'."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Invalid expression"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"


tools = {"web_search": web_search, "calculator": calculator}
llm = ChatOllama(model="llama3.2:3b", num_gpu=0).bind_tools(list(tools.values()))


def run_agent(task):
    messages = [HumanMessage(task)]
    for _ in range(5):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content
        for call in ai.tool_calls:
            result = tools[call["name"]].invoke(call["args"])
            print(f"  [tool] {call['name']}({call['args']}) -> {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Stopped: too many steps"


tasks = [
    "What is 12 * 34 + 100?",
    "Search the web for what LangChain is.",
    "Calculate (250 - 50) / 4, then tell me the result in one sentence.",
]

for i, t in enumerate(tasks, 1):
    print(f"\n=== Task {i}: {t}")
    print("Answer:", run_agent(t))