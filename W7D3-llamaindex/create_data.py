import os

os.makedirs("data", exist_ok=True)

docs = {
    "python.txt": "Python is a high-level programming language created by Guido van Rossum and first released in 1991. It is known for readable syntax and is widely used in web development, data science and automation. Popular Python libraries include NumPy, Pandas and Flask. Python uses indentation to define code blocks.",
    "ollama.txt": "Ollama is a tool for running large language models locally on your own computer. It supports models such as llama3.2 and qwen2.5. Ollama exposes a local API on port 11434. Running models locally keeps data private and avoids cloud costs.",
    "chromadb.txt": "ChromaDB is an open-source vector database designed for AI applications. It stores embeddings and lets you search them by similarity. Chroma supports metadata filtering and persistent storage on disk. It is commonly used for retrieval augmented generation.",
    "rag.txt": "Retrieval Augmented Generation, or RAG, combines a retriever with a language model. First, relevant document chunks are retrieved for a question. Then the language model uses those chunks as context to write a grounded answer. RAG reduces hallucinations and lets models use private data.",
    "git.txt": "Git is a distributed version control system created by Linus Torvalds in 2005. Developers use branches to work on features separately. A pull request asks the team to review and merge a branch into main. Common commands are commit, push, pull and checkout.",
}

for name, text in docs.items():
    with open(os.path.join("data", name), "w", encoding="utf-8") as f:
        f.write(text)

print("Created", len(docs), "files in data/")