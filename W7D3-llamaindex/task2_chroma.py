import time
import chromadb
from llama_index.core import (
    Settings, SimpleDirectoryReader, VectorStoreIndex, StorageContext
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

Settings.llm = Ollama(
    model="qwen2.5:3b",
    request_timeout=300.0,
    context_window=2048,
    additional_kwargs={"num_gpu": 0},
)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# 1. Connect to ChromaDB
db = chromadb.PersistentClient(path="./chroma_db")
try:
    db.delete_collection("llamaindex_docs")  # fresh start on re-runs
except Exception:
    pass
collection = db.create_collection("llamaindex_docs")
vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 2. Index the same documents, now stored in ChromaDB
documents = SimpleDirectoryReader("data").load_data()
index = VectorStoreIndex.from_documents(
    documents, storage_context=storage_context
)
print("Chroma collection count:", collection.count())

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

# 3. Read the in-memory latencies saved by task 1
task1 = []
with open("results_task1.txt", encoding="utf-8") as f:
    for line in f:
        if line.startswith("Latency:"):
            task1.append(float(line.split(":")[1].replace("s", "")))

# 4. Re-run the queries
lines = []
chroma_times = []
for i, q in enumerate(queries, 1):
    start = time.time()
    response = query_engine.query(q)
    latency = time.time() - start
    chroma_times.append(latency)
    sources = {n.node.metadata.get("file_name") for n in response.source_nodes}
    block = (
        f"Q{i}: {q}\n"
        f"Answer: {str(response).strip()}\n"
        f"Sources: {', '.join(sorted(sources))}\n"
        f"Latency: {latency:.2f}s\n"
    )
    print(block)
    lines.append(block)

# 5. Compare latency
summary = ["\n=== Latency comparison (seconds) ===",
           f"{'Query':<6}{'In-memory':>12}{'ChromaDB':>12}"]
for i, (a, b) in enumerate(zip(task1, chroma_times), 1):
    summary.append(f"Q{i:<5}{a:>12.2f}{b:>12.2f}")
summary.append(f"{'Avg':<6}{sum(task1)/len(task1):>12.2f}"
               f"{sum(chroma_times)/len(chroma_times):>12.2f}")
print("\n".join(summary))

with open("results_task2.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n".join(summary))