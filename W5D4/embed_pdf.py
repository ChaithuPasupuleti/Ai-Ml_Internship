import chromadb
from pypdf import PdfReader

reader = PdfReader("sample.pdf")
text = ""
for page in reader.pages:
    text += (page.extract_text() or "") + "\n"

# split into chunks of ~500 characters with a small overlap
chunks = []
size, overlap = 500, 50
for i in range(0, len(text), size - overlap):
    chunk = text[i:i + size].strip()
    # skip reference/citation chunks (links, archive notes)
    if chunk and "http" not in chunk and "Archived" not in chunk and "Retrieved" not in chunk:
        chunks.append(chunk)

client = chromadb.PersistentClient(path="./chroma_db")

# delete the old collection so the bad chunks are removed
try:
    client.delete_collection("pdf_chunks")
except Exception:
    pass

collection = client.get_or_create_collection(
    name="pdf_chunks",
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=[f"chunk{i}" for i in range(len(chunks))],
    documents=chunks,
    metadatas=[{"source": "sample.pdf", "chunk": i} for i in range(len(chunks))],
)

print("Chunks stored:", collection.count())