import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="tech_docs")

# Search 1: similarity search (cosine)
print("=== Similarity search ===")
query = "How do computers understand human language?"
results = collection.query(query_texts=[query], n_results=3)

print("Query:", query)
for doc, dist in zip(results["documents"][0], results["distances"][0]):
    print(f"  distance={dist:.3f} | {doc}")

# Search 2: metadata filtering
print("\n=== Metadata filtering (category = database) ===")
query2 = "storing data"
results2 = collection.query(
    query_texts=[query2],
    n_results=3,
    where={"category": "database"}
)

print("Query:", query2)
for doc, dist in zip(results2["documents"][0], results2["distances"][0]):
    print(f"  distance={dist:.3f} | {doc}")