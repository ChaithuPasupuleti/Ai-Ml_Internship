import chromadb
import ollama
from pypdf import PdfReader

PDF_FILE = "sample.pdf"
QUESTION = "What does the // operator do in Python?"

# 1. Read the PDF text
reader = PdfReader(PDF_FILE)
full_text = " ".join((page.extract_text() or "") for page in reader.pages)
words = full_text.split()
print("Words in PDF:", len(words))

# 2. Split into chunks of 150 words, with 30 words overlap
chunks = []
step = 120
for start in range(0, len(words), step):
    chunk = " ".join(words[start:start + 150])
    if chunk:
        chunks.append(chunk)
print("Chunks created:", len(chunks))

# 3. Store the chunks in a new collection
client = chromadb.PersistentClient(path="./data/chroma_db")
try:
    client.delete_collection("pdf_chunks")
except Exception:
    pass
collection = client.create_collection(
    name="pdf_chunks", metadata={"hnsw:space": "cosine"}
)

embeddings = [
    ollama.embeddings(model="nomic-embed-text", prompt="search_document: " + c)["embedding"]
    for c in chunks
]
collection.add(
    ids=[f"chunk{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
)

# 4. Retrieve the top 3 chunks for the question
q_emb = ollama.embeddings(
    model="nomic-embed-text", prompt="search_query: " + QUESTION
)["embedding"]
results = collection.query(query_embeddings=[q_emb], n_results=3)
top_chunks = results["documents"][0]

print("\n--- Top 3 chunks ---")
for i, c in enumerate(top_chunks, 1):
    print(f"\n[{i}] {c[:200]}...")

# 5. Pass the chunks to the LLM
context = "\n\n".join(top_chunks)
prompt = (
    "Answer the question in 2 or 3 short sentences using only the context below. "
    "If the answer is not in the context, say you don't know.\n\n"
    f"Context:\n{context}\n\nQuestion: {QUESTION}\n\nAnswer:"
)
response = ollama.generate(
    model="llama3.2:3b",
    prompt=prompt,
    options={"temperature": 0, "num_predict": 150},
)

print("\n--- LLM answer ---")
print(response["response"])