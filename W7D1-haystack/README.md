# W7D1 - Haystack BM25 Retrieval

## What this does
- Downloads 5 research papers as PDFs (download_pdfs.py)
- Splits them into 371 chunks of 200 words and stores them in an in-memory document store (indexing.py)
- Retrieves the top 3 chunks for 10 questions using BM25 (search_bm25.py)
- Full output is saved in bm25_results.txt

## Papers used
Attention Is All You Need, BERT, RAG, GPT-3, ResNet

## How to run
1. pip install haystack-ai pypdf sentence-transformers
2. python download_pdfs.py
3. python search_bm25.py

## Results (judged on the top result)

| # | Question | Verdict |
|---|----------|---------|
| 1 | What is the Transformer architecture? | Partly |
| 2 | What is self-attention? | Partly |
| 3 | How does multi-head attention work? | Good |
| 4 | How does BERT use masked language modeling? | Good |
| 5 | What is the next sentence prediction task in BERT? | Partly |
| 6 | What is retrieval-augmented generation? | Good |
| 7 | How many parameters does GPT-3 have? | Wrong |
| 8 | What is few-shot learning in GPT-3? | Good |
| 9 | What is a residual learning framework? | Good |
| 10 | What is the degradation problem in deep networks? | Good |

Score: 6 good, 3 partly, 1 wrong.

## Observation
BM25 only matches keywords, so it found the right paper for most questions. It struggled when the question needed meaning instead of exact words, such as Q7, where it returned BERT chunks that merely contained "parameters".