import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

docs = [
    ("Python is a popular programming language used for web, data and AI.", "programming"),
    ("Java is an object-oriented language widely used in enterprise software.", "programming"),
    ("SQL is used to query and manage data in relational databases.", "database"),
    ("MongoDB is a NoSQL database that stores data as JSON-like documents.", "database"),
    ("MySQL is an open-source relational database management system.", "database"),
    ("Git is a version control system for tracking code changes.", "tools"),
    ("GitHub is a platform for hosting repositories and raising pull requests.", "tools"),
    ("Docker packages applications into containers for easy deployment.", "tools"),
    ("Machine learning lets computers learn patterns from data.", "ai"),
    ("Deep learning uses neural networks with many layers.", "ai"),
    ("Embeddings convert text into numeric vectors that capture meaning.", "ai"),
    ("ChromaDB is a vector database used to store and search embeddings.", "ai"),
    ("Ollama lets you run large language models locally on your computer.", "ai"),
    ("RAG combines document retrieval with an LLM to give grounded answers.", "ai"),
    ("VLSI is the process of designing integrated circuits with millions of transistors.", "electronics"),
    ("A microcontroller is a small computer on a single chip.", "electronics"),
    ("An op-amp is a basic analog building block used in amplifiers.", "electronics"),
    ("REST APIs let applications communicate over HTTP.", "web"),
    ("HTML and CSS are used to build and style web pages.", "web"),
    ("Cloud computing provides servers and storage over the internet.", "cloud"),
]

collection.add(
    ids=[f"doc{i+1}" for i in range(len(docs))],
    documents=[d[0] for d in docs],
    metadatas=[{"category": d[1]} for d in docs],
)

print("Total documents:", collection.count())
