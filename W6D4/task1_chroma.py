import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="tech_docs",
    metadata={"hnsw:space": "cosine"}
)

documents = [
    "Python is a popular programming language for AI and data science.",
    "Machine learning lets computers learn patterns from data.",
    "Neural networks are inspired by the human brain.",
    "Deep learning uses many layers of neural networks.",
    "Natural language processing helps computers understand text.",
    "ChromaDB is an open-source vector database.",
    "FAISS is a library for fast similarity search by Facebook.",
    "Embeddings turn text into lists of numbers.",
    "Cosine similarity measures the angle between two vectors.",
    "Ollama runs large language models on your own computer.",
    "LangChain helps build applications using LLMs.",
    "RAG combines document retrieval with an LLM answer.",
    "Git is a tool for tracking changes in code.",
    "GitHub hosts Git repositories online.",
    "SQL is used to query relational databases.",
    "MongoDB stores data as flexible JSON-like documents.",
    "REST APIs let apps talk to each other over HTTP.",
    "VLSI design is about building integrated circuits.",
    "Transformers are the architecture behind modern LLMs.",
    "Prompt engineering is writing good instructions for LLMs.",
]

categories = ["programming", "ai", "ai", "ai", "ai",
              "database", "database", "ai", "ai", "ai",
              "ai", "ai", "tools", "tools", "database",
              "database", "programming", "hardware", "ai", "ai"]

ids = [f"doc{i+1}" for i in range(20)]
metadatas = [{"category": c} for c in categories]

collection.add(documents=documents, metadatas=metadatas, ids=ids)

print("Documents in collection:", collection.count())