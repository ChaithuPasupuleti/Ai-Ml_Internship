"""Score the assistant with Ragas and log the results to MLflow."""
import math

import mlflow
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy

from crew import run_crew
from research import build_store, embeddings, llm

QUESTION = "What does Ragas do?"

store = build_store()
contexts = [d.page_content for d in store.similarity_search(QUESTION, k=3)]
answer = run_crew(QUESTION, contexts)

dataset = EvaluationDataset.from_list(
    [{"user_input": QUESTION, "response": answer, "retrieved_contexts": contexts}]
)
result = evaluate(
    dataset,
    metrics=[Faithfulness(), ResponseRelevancy(strictness=1)],
    llm=LangchainLLMWrapper(llm),
    embeddings=LangchainEmbeddingsWrapper(embeddings),
    run_config=RunConfig(timeout=900, max_workers=1),
)
row = result.to_pandas().iloc[0]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("research-assistant")
with mlflow.start_run():
    mlflow.log_params({"model": "qwen2.5:3b", "question": QUESTION, "top_k": 3})
    for name in ["faithfulness", "answer_relevancy"]:
        score = float(row[name])
        print(f"{name}: {score:.2f}")
        if not math.isnan(score):
            mlflow.log_metric(name, score)

print("\nAnswer:", answer)
print("Logged to MLflow.")