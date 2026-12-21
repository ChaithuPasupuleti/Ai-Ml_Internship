# W7D5: Multi-document RAG System

A local RAG system built with LlamaIndex, Ollama and qwen2.5:3b that answers questions over several documents.

## How it works
1. `docs/` holds 3 documents (rag.txt, ollama.txt, llamaindex.txt).
2. LlamaIndex loads them and splits them into chunks.
3. `nomic-embed-text` turns the chunks into embeddings, which are stored in a vector index.
4. For each question, the 3 most similar chunks are retrieved.
5. `qwen2.5:3b` (running on CPU through Ollama) writes the answer from those chunks.

## Files
- `rag_system.py`: builds the index and answers 4 test questions
- `docs/`: the source documents
- `screenshots/`: output evidence

## How to run
```
pip install llama-index llama-index-llms-ollama llama-index-embeddings-ollama
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python rag_system.py
```

## Result
All 4 questions were answered correctly. The last question needed facts from all 3 documents, and the sources were listed for each answer.

## Notes
The CIA tool was not working, so the CIA interactions were not completed.