import chromadb
import ollama
from pypdf import PdfReader

PDF_PATH = "sample.pdf"
MODEL = "qwen2.5:3b"

# 1. Read the PDF
reader = PdfReader(PDF_PATH)
text = ""
for page in reader.pages:
    text += (page.extract_text() or "") + "\n"

# 2. Split into chunks (150 words, 30 overlap)
words = text.split()
chunks = []
size, overlap = 150, 30
for i in range(0, len(words), size - overlap):
    chunks.append(" ".join(words[i:i + size]))
print("Total chunks:", len(chunks))

# 3. Store chunks in ChromaDB (embeddings are made automatically)
client = chromadb.PersistentClient(path="./chroma_db")
try:
    client.delete_collection("pdf_chunks")
except Exception:
    pass
col = client.create_collection("pdf_chunks", metadata={"hnsw:space": "cosine"})
col.add(documents=chunks, ids=[f"chunk{i}" for i in range(len(chunks))])

# 4. Ask a question and retrieve the top 3 chunks
question = input("Ask a question about the PDF: ")
results = col.query(query_texts=[question], n_results=3)
top_chunks = results["documents"][0]

print("\n--- Top 3 chunks ---")
for i, c in enumerate(top_chunks, 1):
    print(f"[{i}] {c[:200]}...\n")

# 5. Pass the chunks to the LLM
context = "\n\n".join(top_chunks)
prompt = f"Answer using only this context.\n\nContext:\n{context}\n\nQuestion: {question}"

response = ollama.chat(
    model=MODEL,
    messages=[{"role": "user", "content": prompt}],
    options={"num_gpu": 0},
)
print("--- Answer ---")
print(response["message"]["content"])