from pathlib import Path
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever, InMemoryEmbeddingRetriever
from haystack_integrations.components.embedders.sentence_transformers import SentenceTransformersTextEmbedder
from indexing_dense import build_dense_store

# (question, PDF that should contain the answer)
questions = [
    ("What is the Transformer architecture?", "attention_is_all_you_need.pdf"),
    ("What is self-attention?", "attention_is_all_you_need.pdf"),
    ("How does multi-head attention work?", "attention_is_all_you_need.pdf"),
    ("How does BERT use masked language modeling?", "bert.pdf"),
    ("What is the next sentence prediction task in BERT?", "bert.pdf"),
    ("What is retrieval-augmented generation?", "rag.pdf"),
    ("How many parameters does GPT-3 have?", "gpt3.pdf"),
    ("What is few-shot learning in GPT-3?", "gpt3.pdf"),
    ("What is a residual learning framework?", "resnet.pdf"),
    ("What is the degradation problem in deep networks?", "resnet.pdf"),
]

store = build_dense_store()
bm25 = InMemoryBM25Retriever(document_store=store, top_k=3)
dense = InMemoryEmbeddingRetriever(document_store=store, top_k=3)
embedder = SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
embedder.warm_up()


def source(doc):
    return Path(str(doc.meta.get("file_path", "?"))).name


lines = []
bm25_hits = dense_hits = 0

for q, expected in questions:
    bm25_docs = bm25.run(query=q)["documents"]
    emb = embedder.run(text=q)["embedding"]
    dense_docs = dense.run(query_embedding=emb)["documents"]

    b = sum(source(d) == expected for d in bm25_docs)
    d_ = sum(source(d) == expected for d in dense_docs)
    bm25_hits += b
    dense_hits += d_

    lines.append("=" * 60)
    lines.append(f"QUESTION: {q}   (expected: {expected})")
    lines.append(f"BM25  precision@3: {b}/3")
    for i, doc in enumerate(bm25_docs, 1):
        lines.append(f"  {i}. [{source(doc)}] {doc.content[:120]!r}")
    lines.append(f"DENSE precision@3: {d_}/3")
    for i, doc in enumerate(dense_docs, 1):
        lines.append(f"  {i}. [{source(doc)}] {doc.content[:120]!r}")

total = len(questions) * 3
lines.append("=" * 60)
lines.append(f"OVERALL BM25  precision@3: {bm25_hits}/{total} = {bm25_hits / total:.2f}")
lines.append(f"OVERALL DENSE precision@3: {dense_hits}/{total} = {dense_hits / total:.2f}")

output = "\n".join(lines)
print(output)
(Path(__file__).parent / "comparison_results.txt").write_text(output, encoding="utf-8")