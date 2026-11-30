import sys

import chromadb
import ollama

client = chromadb.PersistentClient(path="./data/chroma_db")

try:
    collection = client.get_collection("docs")
except Exception:
    sys.exit("Collection 'docs' not found - run chroma_setup.py first.")


def embed(text: str) -> list[float]:
    try:
        return ollama.embeddings(
            model="nomic-embed-text", prompt="search_query: " + text
        )["embedding"]
    except Exception as e:
        raise RuntimeError(f"Embedding failed for '{text[:30]}...': {e}")


def show(results):
    if not results["documents"] or not results["documents"][0]:
        print("  No matches.")
        return
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"  distance={dist:.4f} | {meta['category']} | {doc}")


# Part A: similarity search (cosine)
query_a = "What is a vector database?"
print("\nSimilarity search:", query_a)
show(collection.query(query_embeddings=[embed(query_a)], n_results=3))

# Part B: metadata filtering (only 'electronics' docs)
query_b = "How are chips made?"
print("\nFiltered search (category = electronics):", query_b)
show(
    collection.query(
        query_embeddings=[embed(query_b)],
        n_results=3,
        where={"category": "electronics"},
    )
)