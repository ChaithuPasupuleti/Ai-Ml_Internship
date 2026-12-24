import nest_asyncio
nest_asyncio.apply = lambda *args, **kwargs: None
import json, sys
from ragas import evaluate, EvaluationDataset, RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_ollama import ChatOllama
from rag import build, answer, emb

size = int(sys.argv[1]) if len(sys.argv) > 1 else 500
k = int(sys.argv[2]) if len(sys.argv) > 2 else 3

with open("qa.json", encoding="utf-8") as f:
    qa = json.load(f)

retriever = build(size, k)
rows = []
for i, item in enumerate(qa, 1):
    print("Answering", i)
    response, contexts = answer(retriever, item["question"])
    rows.append({"user_input": item["question"], "response": response,
                 "retrieved_contexts": contexts, "reference": item["answer"]})

judge = ChatOllama(model="qwen2.5:3b", temperature=0, num_gpu=0,
                   num_ctx=8192, format="json")
result = evaluate(
    EvaluationDataset.from_list(rows),
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=LangchainLLMWrapper(judge),
    embeddings=LangchainEmbeddingsWrapper(emb),
    run_config=RunConfig(timeout=1800, max_workers=1),
)

df = result.to_pandas()
df.to_csv(f"results_{size}_{k}.csv", index=False)
print(f"\nchunk_size={size}, k={k}")
print(df.mean(numeric_only=True).round(3))