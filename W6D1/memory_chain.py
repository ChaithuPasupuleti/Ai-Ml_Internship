"""
LangChain Fundamentals - Memory (RunnableWithMessageHistory)
Full conversation buffer, the modern equivalent of ConversationBufferMemory.
Requires Ollama running with the llama3.2:3b model.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

store = {}


def make_chat_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Keep answers short (1-2 sentences)."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    llm = ChatOllama(model="llama3.2:3b", num_gpu=0)
    return prompt | llm | StrOutputParser()


def get_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


def main():
    chat = RunnableWithMessageHistory(
        make_chat_chain(),
        get_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    turns = [
        "Hi, my name is Chaithanya.",
        "I am learning LangChain.",
        "What is my name?",
        "What am I learning?",
        "Summarize our conversation in one sentence.",
    ]
    config = {"configurable": {"session_id": "demo"}}

    for i, msg in enumerate(turns, 1):
        try:
            print(f"\nTurn {i} | You: {msg}")
            print("AI:", chat.invoke({"input": msg}, config=config))
        except Exception as e:
            print(f"Error on turn {i}: {e}")

    print("\n--- Messages stored in memory ---")
    print(len(store["demo"].messages), "messages")


if __name__ == "__main__":
    main()