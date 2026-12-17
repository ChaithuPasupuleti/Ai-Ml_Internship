import time
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# Models (LLM runs on CPU because of the GPU issue)
Settings.llm = Ollama(
    model="qwen2.5:3b",
    request_timeout=300.0,
    context_window=2048,
    additional_kwargs={"num_gpu": 0},
)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# 1. Load the text files and build the index
documents = SimpleDirectoryReader("data").load_data()
print("Loaded", len(documents), "documents")
index = VectorStoreIndex.from_documents(documents)

# 2. Build the query engine
query_engine = index.as_query_engine(similarity_top_k=2)

queries = [
    "Who created Python and when was it released?",
    "Name three popular Python libraries.",
    "What is Ollama used for?",
    "Which port does the Ollama API use?",
    "What is ChromaDB?",
    "Does ChromaDB support metadata filtering?",
    "What does RAG stand for?",
    "How does RAG reduce hallucinations?",
    "Who created Git and in what year?",
    "What is a pull request?",
]

lines = []
for i, q in enumerate(queries, 1):
    start = time.time()
    response = query_engine.query(q)
    latency = time.time() - start
    sources = {n.node.metadata.get("file_name") for n in response.source_nodes}
    block = (
        f"Q{i}: {q}\n"
        f"Answer: {str(response).strip()}\n"
        f"Sources: {', '.join(sorted(sources))}\n"
        f"Latency: {latency:.2f}s\n"
    )
    print(block)
    lines.append(block)

with open("results_task1.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
