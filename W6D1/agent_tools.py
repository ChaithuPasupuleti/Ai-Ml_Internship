"""
LangChain agent with 2 tools: web search (stub) and calculator.
The LLM decides which tool to call, we run it, and feed the result back.
"""

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_ollama import ChatOllama


@tool
def web_search(query: str) -> str:
    """Search the web for information (stub that returns a fixed result)."""
    return f"Stub result for '{query}': The latest stable Python version is 3.13."


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression such as '123 * 456'."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Error: invalid characters in expression"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"


tools = {"web_search": web_search, "calculator": calculator}
llm = ChatOllama(model="llama3.2:3b", num_gpu=0).bind_tools(list(tools.values()))


def run_agent(task, max_steps=5):
    messages = [HumanMessage(task)]
    for _ in range(max_steps):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content
        for call in ai.tool_calls:
            print(f"  [tool] {call['name']}({call['args']})")
            result = tools[call["name"]].invoke(call["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Stopped: too many steps"


def main():
    tasks = [
        "What is the latest stable Python version? Use the web search tool.",
        "What is 123 * 456? Use the calculator tool.",
        "Search for the latest Python version, then multiply 3.13 by 10 using the calculator.",
    ]
    for i, t in enumerate(tasks, 1):
        print(f"\n=== Task {i}: {t}")
        try:
            print("Answer:", run_agent(t))
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
    