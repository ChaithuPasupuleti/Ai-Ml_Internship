from pathlib import Path
from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

# Step 1: index the PDFs
document_store = InMemoryDocumentStore()

indexing = Pipeline()
indexing.add_component("converter", PyPDFToDocument())
indexing.add_component("cleaner", DocumentCleaner())
indexing.add_component("splitter", DocumentSplitter(split_by="word", split_length=200, split_overlap=20))
indexing.add_component("writer", DocumentWriter(document_store=document_store))

indexing.connect("converter", "cleaner")
indexing.connect("cleaner", "splitter")
indexing.connect("splitter", "writer")

files = list(Path("data").glob("*.pdf"))
indexing.run({"converter": {"sources": files}})
print("Documents stored:", document_store.count_documents())

# Step 2: search with BM25
retriever = InMemoryBM25Retriever(document_store=document_store, top_k=3)

questions = [
    "What is the Transformer architecture?",
    "What is self-attention?",
    "How does multi-head attention work?",
    "How does BERT use masked language modeling?",
    "What is the next sentence prediction task in BERT?",
    "What is retrieval-augmented generation?",
    "How many parameters does GPT-3 have?",
    "What is few-shot learning in GPT-3?",
    "What is a residual learning framework?",
    "What is the degradation problem in deep networks?",
]

for q in questions:
    print("\n" + "=" * 60)
    print("QUESTION:", q)
    results = retriever.run(query=q)
    for i, doc in enumerate(results["documents"], 1):
        print(f"\n  Result {i} (score: {doc.score:.2f}) from {doc.meta.get('file_path')}")
        print("  " + doc.content[:150].replace("\n", " "))