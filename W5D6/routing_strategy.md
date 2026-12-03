# W5D6 Task 5: Routing Strategy for My Local LLM Project

## Project
Local Q&A bot using Ollama (llama3.2:3b, qwen2.5:3b) and ChromaDB for RAG over PDFs.

## Goal
Answer every query at the lowest cost that still gives a good answer. The local model costs Rs 0 per token, so it should handle as much as possible. The API is used only when the local model is likely to fail.

## Routing flow (check in this order)
1. **Semantic cache** (cosine similarity >= 0.92): if a similar question was already answered, return the stored answer. Cost: Rs 0, no model call.
2. **Local model (llama3.2:3b)**: use for simple queries.
3. **Cheap API (GPT-4o mini)**: use for medium queries the local model handles poorly.
4. **Strong API (GPT-4o)**: use only for complex or high-stakes queries.

## Rules for choosing the model
| Query type | Example | Goes to |
|---|---|---|
| Repeated or paraphrased question | "Define context window" | Cache |
| Short factual lookup, answer is in one retrieved chunk | "What is a token?" | Local model |
| Summary or explanation using 2 to 3 chunks | "Explain how RAG works" | Local model first, then GPT-4o mini if the answer is weak |
| Needs long context (over about 4,000 tokens) or multi-step reasoning | "Compare these 3 documents and recommend one" | GPT-4o |
| Code generation, maths, or high-stakes answers | "Write a SQL query that joins 3 tables" | GPT-4o mini or GPT-4o |
| Private or sensitive data | Personal documents | Local model only (never sent to an API) |

## How the router decides (simple signals)
- Query length: under 30 tokens is usually simple.
- Retrieval score from ChromaDB: if the best chunk is a close match, the local model can answer; if the match is poor, escalate.
- Keywords: "compare", "analyse", "write code", "step by step" suggest a harder query.
- Fallback: if the local answer is empty, very short, or says "I don't know", retry on GPT-4o mini.

## Expected savings
- From my tests: cache hit rate 33% (Task 3) and 63% input saving from compression (Task 2).
- If 70% of queries stay local or cached, and the rest go to GPT-4o mini or GPT-4o, my audit spreadsheet projects a saving of about 78% against sending everything to GPT-4o.

## Risks and how to handle them
- **Wrong cached answer:** keep the threshold at 0.92 and expire cached entries after a set time.
- **Weak local answers:** log failures and escalate to the API.
- **Misrouted hard question:** review the logs weekly and adjust the keyword and length rules.
- **Quality drop:** re-run my 3-question quality check whenever routing rules change.

## Next steps
- Add the router as a function in the Q&A bot.
- Log the chosen route per request in `usage_log.csv` so cost can be tracked per route.