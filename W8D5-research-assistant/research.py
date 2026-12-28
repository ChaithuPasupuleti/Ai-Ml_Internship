"""Local AI Research Assistant: LangGraph flow (retrieve -> answer)."""
from pathlib import Path
from typing import TypedDict

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pypdf import PdfReader

DOCS_DIR = Path(__file__).parent / "docs"

# num_gpu=0 runs the models on the CPU
llm = ChatOllama(model="qwen2.5:3b", temperature=0, num_gpu=0)
embeddings = OllamaEmbeddings(model="nomic-embed-text", num_gpu=0)


class State(TypedDict):
    question: str
    contexts: list[str]
    answer: str


def load_texts() -> list[str]:
    """Read every .txt and .pdf file in the docs folder."""
    texts = []
    for path in DOCS_DIR.glob("*"):
        if path.suffix.lower() == ".txt":
            # utf-8-sig also handles files saved by PowerShell
            texts.append(path.read_text(encoding="utf-8-sig"))
        elif path.suffix.lower() == ".pdf":
            pages = PdfReader(path).pages
            texts.append("\n".join(page.extract_text() or "" for page in pages))
    return texts


def build_store() -> InMemoryVectorStore:
    """Split the documents into chunks and index them."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = [c for text in load_texts() for c in splitter.split_text(text)]
    if not chunks:
        raise SystemExit("No text found. Add a .txt or .pdf file to the docs folder.")
    return InMemoryVectorStore.from_texts(chunks, embeddings)


def build_graph(store: InMemoryVectorStore):
    """Create the two-step LangGraph pipeline."""

    def retrieve(state: State) -> dict:
        found = store.similarity_search(state["question"], k=3)
        return {"contexts": [doc.page_content for doc in found]}

    def answer(state: State) -> dict:
        if not state["contexts"]:
            return {"answer": "I don't know. No relevant text was found."}
        context = "\n\n".join(state["contexts"])
        prompt = (
            "Answer using only the context. If it is not there, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {state['question']}"
        )
        return {"answer": llm.invoke(prompt).content}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


if __name__ == "__main__":
    app = build_graph(build_store())
    question = input("Ask a question: ")
    print("\nAnswer:", app.invoke({"question": question})["answer"])