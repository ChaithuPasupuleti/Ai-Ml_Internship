import re
import chromadb
import ollama

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("pdf_chunks")

question = "What is artificial intelligence?"

# retrieve top 3 chunks
results = collection.query(query_texts=[question], n_results=3)
chunks = results["documents"][0]

print("=== Retrieved chunks ===")
for i, c in enumerate(chunks, 1):
    print(f"\n[{i}] {c}")

# clean the text: remove extra spaces/line breaks and citation marks like [439]
clean = [re.sub(r"\[\w+\]", "", re.sub(r"\s+", " ", c)).strip() for c in chunks]
context = "\n\n".join(clean)

prompt = f"""Answer the question in 2-3 sentences using only the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {question}"""

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": prompt}],
    options={"temperature": 0.3, "num_gpu": 0},
)

print("\n=== LLM answer ===")
print(response["message"]["content"])