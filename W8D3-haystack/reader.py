from pathlib import Path
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack_integrations.components.readers.transformers import TransformersExtractiveReader
from indexing_dense import build_dense_store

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

store = build_dense_store()
retriever = InMemoryBM25Retriever(document_store=store, top_k=3)
reader = TransformersExtractiveReader(model="deepset/roberta-base-squad2-distilled")
reader.warm_up()

lines = []
for q in questions:
    docs = retriever.run(query=q)["documents"]
    answers = reader.run(query=q, documents=docs, top_k=1)["answers"]
    best = next((a for a in answers if a.data), None)
    lines.append(f"Q: {q}")
    if best:
        source = Path(best.document.meta.get("file_path", "?")).name
        lines.append(f"A: {best.data}  (score {best.score:.2f}, from {source})")
    else:
        lines.append("A: no answer found")
    lines.append("")

output = "\n".join(lines)
print(output)
(Path(__file__).parent / "reader_results.txt").write_text(output, encoding="utf-8")