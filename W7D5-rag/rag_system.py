from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# Qwen answers the questions, nomic-embed-text searches the documents
Settings.llm = Ollama(
    model="qwen2.5:3b",
    request_timeout=300.0,
    additional_kwargs={"num_gpu": 0},
)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# Load all documents from the docs folder
documents = SimpleDirectoryReader("docs").load_data()
print(f"Loaded {len(documents)} documents")

# Build the index and the query engine
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine(similarity_top_k=3)

questions = [
    "What is RAG?",
    "Why is running models locally useful?",
    "What does LlamaIndex do with documents?",
    "How do Ollama, LlamaIndex and RAG work together?",
]

for q in questions:
    response = query_engine.query(q)
    print(f"\nQuestion: {q}")
    print(f"Answer: {response}")
    sources = {n.node.metadata["file_name"] for n in response.source_nodes}
    print(f"Sources: {sources}")