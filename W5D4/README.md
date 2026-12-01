# W5D4: Semantic Search with ChromaDB

## Objective
Install ChromaDB, create a collection with 20 documents and embeddings, run similarity search and metadata filtering, and combine ChromaDB with Ollama to answer questions from a PDF.

## Setup
```
pip install chromadb pypdf ollama
ollama pull qwen2.5:3b
```

## Files
| File | Purpose |
|------|---------|
| `add_docs.py` | Creates the `knowledge_base` collection and adds 20 documents with metadata |
| `search.py` | Cosine similarity search and metadata filtering |
| `embed_pdf.py` | Splits `sample.pdf` into chunks and stores them in the `pdf_chunks` collection |
| `rag.py` | Retrieves the top 3 chunks and passes them to Ollama to answer a question |
| `output_search.png` | Output screenshot of search results |
| `output_rag.png` | Output screenshot of the RAG answer |

## How to Run
```
python add_docs.py
python search.py
python embed_pdf.py
python rag.py
```

## Results
- 20 documents were stored with cosine distance. The query "How do I store and search vectors?" returned the ChromaDB and embeddings documents first.
- Metadata filtering with `category = database` returned only database documents.
- The PDF was a Wikipedia page on Artificial Intelligence. After removing reference chunks, 223 chunks were stored.
- For the question "What is artificial intelligence?", the top 3 chunks were retrieved and qwen2.5:3b gave an answer that matched them.

## Issues Faced
- The reference section of the PDF produced messy chunks (links, citations). I filtered out chunks containing "http", "Archived" and "Retrieved".
- Ollama gave garbage output (`@@@@`) and crashed with "token repeat limit reached" when using the GPU. Setting `num_gpu` to 0 so it runs on the CPU fixed it.

## Git
- Branch: `feat/aiml-W5-chaithanya`
- Commit: `feat: chromadb - vector store setup and retrieval`