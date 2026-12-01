import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("knowledge_base")

# Part A: cosine similarity search
print("=== Similarity search ===")
query = "How do I store and search vectors?"
results = collection.query(query_texts=[query], n_results=3)

for doc, dist in zip(results["documents"][0], results["distances"][0]):
    print(f"Distance: {dist:.4f} | {doc}")

# Part B: metadata filtering
print("\n=== Metadata filter (category = database) ===")
results = collection.query(
    query_texts=["storing data"],
    n_results=3,
    where={"category": "database"},
)

for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(f"{meta['category']} | {doc}")