# W7D3: LlamaIndex - Document Indexing & Querying

## What I did
- Indexed 5 text files (`data/`) with LlamaIndex VectorStoreIndex using Ollama embeddings (nomic-embed-text).
- Built a QueryEngine (qwen2.5:3b, CPU) and ran 10 queries; verified answers against the source files.
- Connected LlamaIndex to ChromaDB as the vector store and re-ran the same 10 queries.

## Files
- `create_data.py` - creates the 5 text files
- `task1_index.py` - in-memory index + 10 queries
- `task2_chroma.py` - ChromaDB index + 10 queries + latency comparison
- `results_task1.txt`, `results_task2.txt` - outputs

## Results
- All 10 answers matched the source documents.
- Average latency: in-memory 15.47s vs ChromaDB 14.27s.
- Latency is mostly LLM generation time on CPU, so the vector store makes little difference with only 5 small documents. ChromaDB's benefit is persistence and scaling to larger data.