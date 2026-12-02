# W5D3 task: ChromaDB - Vector Store Setup & Embedding Documents.

Include these sections:
1. Title and short objective
2. Files in the folder:
   - chroma_setup.py: creates a ChromaDB collection (cosine) and embeds 20 documents with nomic-embed-text
   - search.py: cosine similarity search and metadata filtering
   - rag.py: reads sample.pdf, splits it into 104 chunks (150 words, 30 overlap), retrieves the top 3 chunks, and passes them to llama3.2:3b
3. Setup: pip install chromadb ollama pypdf, ollama pull nomic-embed-text, and how to run each script
4. Results:
   - 20 documents stored in the collection
   - "What is a vector database?" returned the ChromaDB document first (distance 0.2290)
   - Filtered search for category = electronics returned only electronics documents
   - RAG answer for "What does the // operator do in Python?" was floor division, which I verified against the PDF
5. Problems and fixes:
   - Search results were poor until I added the "search_document: " and "search_query: " prefixes required by nomic-embed-text
   - llama3.2:3b and qwen2.5:3b printed gibberish; fixed by running Ollama CPU-only (CUDA_VISIBLE_DEVICES=-1 and OLLAMA_VULKAN=0)
6. What I learned (3 short bullet points)
7. CIA reviews: 3 interactions (setup script review, search script review, rag script review)

Keep it short, simple, and in Markdown.