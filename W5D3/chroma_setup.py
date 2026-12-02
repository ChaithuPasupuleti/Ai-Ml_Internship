"""
chroma_setup.py - Create a ChromaDB collection, embed 20 documents
using Ollama (nomic-embed-text) and store them.
"""

import os
import sys

import chromadb
import ollama

# 1. Check that the Ollama server is running
try:
    ollama.list()
except Exception as exc:
    sys.exit(f"Could not talk to Ollama: {exc}")

# 2. Create a persistent Chroma client
DB_DIR = "./data/chroma_db"
os.makedirs(DB_DIR, exist_ok=True)
client = chromadb.PersistentClient(path=DB_DIR)

collection = client.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"},
)

# 3. Documents and metadata
documents = [
    ("Python is a popular programming language for AI.", "programming"),
    ("Java is widely used for enterprise applications.", "programming"),
    ("SQL is used to query relational databases.", "database"),
    ("MongoDB stores data as flexible JSON-like documents.", "database"),
    ("MySQL is an open-source relational database.", "database"),
    ("Git tracks changes in source code over time.", "tools"),
    ("GitHub hosts repositories and supports pull requests.", "tools"),
    ("Docker packages apps into portable containers.", "tools"),
    ("Machine learning lets computers learn from data.", "ai"),
    ("Neural networks are inspired by the human brain.", "ai"),
    ("Large language models generate human-like text.", "ai"),
    ("Embeddings turn text into lists of numbers.", "ai"),
    ("Ollama runs large language models locally.", "ai"),
    ("ChromaDB is a vector database for embeddings.", "database"),
    ("VLSI is the process of designing integrated circuits.", "electronics"),
    ("A transistor is the basic building block of chips.", "electronics"),
    ("An FPGA is a reconfigurable digital circuit.", "electronics"),
    ("REST APIs let applications talk over HTTP.", "web"),
    ("HTML structures the content of web pages.", "web"),
    ("CSS styles how web pages look.", "web"),
]

ids = [f"doc{i}" for i in range(len(documents))]
texts = [d[0] for d in documents]
metas = [{"category": d[1]} for d in documents]


# 4. Embedding helper (nomic-embed-text needs a prefix)
def embed(text: str) -> list[float]:
    try:
        return ollama.embeddings(
            model="nomic-embed-text", prompt="search_document: " + text
        )["embedding"]
    except Exception as e:
        raise RuntimeError(f"Embedding failed for '{text[:30]}...': {e}")


embeddings = [embed(t) for t in texts]

# 5. Store in the collection
collection.upsert(
    ids=ids,
    documents=texts,
    metadatas=metas,
    embeddings=embeddings,
)

print("Collection populated - document count:", collection.count())