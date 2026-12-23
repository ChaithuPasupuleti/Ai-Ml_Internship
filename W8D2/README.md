# W8D2: RAG Evaluation with Ragas

Pipeline: LangChain + ChromaDB + Ollama (qwen2.5:3b, nomic-embed-text)
Data: Ragas paper (arXiv 2309.15217), 10 generated Q&A pairs

## Baseline (chunk_size=500, k=3)
| Metric | Score |
|---|---|
| faithfulness | 0.542 |
| answer_relevancy | 0.955 |
| context_precision | 0.775 |
| context_recall | 0.787 |

## Optimisation
Faithfulness was lowest. With chunk_size=1000, k=3 it rose to 0.600.
Only faithfulness was re-evaluated.

## Limitations
- One check timed out in the baseline run.
- Only 10 questions, and some are weak, so the gain may not be significant.
- The same small model wrote the Q&A, answered and judged. 
## CIA review
CIA was not working on 23 Dec 2026, so the code review is pending.