# W5D6: LLM Cost Optimisation (Token Economics & Caching)

## Summary
This task measures what an LLM request actually costs in tokens and applies three techniques to reduce that cost: prompt compression, semantic caching, and model routing. It builds on my local Ollama setup (llama3.2:3b) from earlier in Week 5.

## Files
| File | Purpose |
|------|---------|
| `token_count.py` | Task 1: token counts for 5 prompt sizes using tiktoken |
| `context.txt` | About 1,550-word sample text used as the RAG context |
| `compress.py` | Task 2: LLMLingua compression at rate=0.4 |
| `compressed.txt` | Compressed version of the context |
| `quality_check.py` | Task 2: asks the same 3 questions with original vs compressed context |
| `quality_results.txt` | Answers from both versions |
| `task2_notes.txt` | Notes on compression quality |
| `semantic_cache.ipynb` | Task 3: semantic cache notebook |
| `cost_tracker.py` | Task 4: token usage logger and daily INR total |
| `usage_log.csv` | Task 4: log of token usage per request |
| `token_cost_audit.xlsx` | Deliverable: baseline vs optimised spend |
| `routing_strategy.md` | Task 5: routing strategy document |

## Setup
```bash
python -m pip install tiktoken llmlingua sentence-transformers numpy ollama ipykernel
```

## Task 1: Token counting (tiktoken)
Measured tokens for 5 prompt sizes using the `gpt-4o` encoding.

| Prompt size (repeats) | Tokens | Est. input cost (USD, GPT-4o) |
|---|---|---|
| 1 | 14 | $0.000070 |
| 5 | 66 | $0.000330 |
| 20 | 261 | $0.001305 |
| 50 | 651 | $0.003255 |
| 100 | 1301 | $0.006505 |

Cost grows in a straight line with token count, so shorter prompts are cheaper.

## Task 2: Prompt compression (LLMLingua, rate=0.4)
- Original: 1,788 tokens
- Compressed: 656 tokens
- Saving: about 63%

Quality check with llama3.2:3b on 3 questions:
- Token definition: compressed answer was less accurate
- Five cost techniques: compressed answer missed one technique and added a vague one
- Semantic cache question: both answers correct

**Finding:** compression gives a big saving, but small details can be lost. A higher rate (for example 0.6) may keep more quality.

## Task 3: Semantic cache
- Embedding model: all-MiniLM-L6-v2 (384-dimension vectors)
- 20 Q&A pairs stored, lookup by cosine similarity, threshold 0.92
- Test result: 2 hits and 4 misses out of 6 questions
- Paraphrases scored 0.95 to 0.96 (served from cache); unrelated questions scored 0.14 to 0.16 (correct misses)
- "Tell me about semantic cache" scored 0.85, a near-miss just under the threshold

**Finding:** a lower threshold saves more LLM calls but risks returning a wrong answer, so 0.92 is a safe starting point.

## Task 4: Cost tracker in INR
- `cost_tracker.py` sends 5 questions to llama3.2:3b, logs input and output tokens to `usage_log.csv`, and prints a daily total in INR.
- Rate used: Rs 95 per USD. Prices are from the course page (GPT-4o and GPT-4o mini).
- Result for 5 requests (152 input, 1668 output tokens): Rs 2.4491 on GPT-4o vs Rs 0.0973 on GPT-4o mini. The local model costs Rs 0.
- `token_cost_audit.xlsx` compares baseline (all GPT-4o) with optimised (compression + cache + routing): about 78% saving, with a monthly projection at 10,000 requests per day.

## Task 5: Routing strategy
See `routing_strategy.md`. Order of checks: semantic cache, then local model, then GPT-4o mini, then GPT-4o only for complex queries. Private data stays on the local model.

## Screenshots
- `task1_output.png`
- `task2_output.png`
- `task3_output.png`
- `task4_output.png`

## Key learnings
- Cost is `input_tokens x input_price + output_tokens x output_price`, so input size matters most for RAG apps.
- Compression and caching both reduce calls and tokens, but each needs a quality check.
- A cheap local model plus an API model for hard queries is the most cost-effective setup.