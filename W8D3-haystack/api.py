"""BM25 search API over five arXiv papers, built with Haystack and FastAPI."""
from pathlib import Path
from urllib.request import Request, urlopen
from fastapi import FastAPI, Query
from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

PAPERS = {
    "attention_is_all_you_need": "1706.03762",
    "bert": "1810.04805",
    "gpt3": "2005.14165",
    "rag": "2005.11401",
    "resnet": "1512.03385",
}

# Download any paper that is not already saved locally
data = Path(__file__).parent / "data"
data.mkdir(exist_ok=True)
for name, arxiv_id in PAPERS.items():
    path = data / f"{name}.pdf"
    if not path.exists():
        request = Request(f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "Mozilla/5.0"})
        path.write_bytes(urlopen(request, timeout=30).read())

# Index the PDFs: convert, clean, split into chunks, store in memory
store = InMemoryDocumentStore()
indexing = Pipeline()
indexing.add_component("converter", PyPDFToDocument())
indexing.add_component("cleaner", DocumentCleaner())
indexing.add_component("splitter", DocumentSplitter(split_by="word", split_length=200, split_overlap=20))
indexing.add_component("writer", DocumentWriter(document_store=store))
indexing.connect("converter", "cleaner")
indexing.connect("cleaner", "splitter")
indexing.connect("splitter", "writer")
indexing.run({"converter": {"sources": list(data.glob("*.pdf"))}})

retriever = InMemoryBM25Retriever(document_store=store, top_k=3)
app = FastAPI(title="Haystack BM25 API")


@app.get("/")
def health():
    """Return the API status and the number of indexed chunks."""
    return {"status": "ok", "chunks": store.count_documents()}


@app.get("/search")
def search(q: str = Query(..., min_length=1)):
    """Return the top 3 chunks that match the query."""
    docs = retriever.run(query=q)["documents"]
    return [
        {"source": Path(d.meta.get("file_path", "?")).name, "score": d.score, "text": d.content[:300]}
        for d in docs
    ]