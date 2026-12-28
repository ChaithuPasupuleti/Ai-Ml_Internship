# W8D3: Haystack Retrieval and Reader 

Compares BM25 (keyword) retrieval with dense (embedding) retrieval on 5 PDF papers using Haystack.

## Setup

- Haystack 3.6.0
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (via the `sentence-transformers-haystack` package)

```
pip install haystack-ai pypdf sentence-transformers sentence-transformers-haystack
```

## Documents

5 PDFs in `data/`: attention_is_all_you_need, bert, gpt3, rag, resnet.

## Pipeline

PyPDFToDocument → DocumentCleaner → DocumentSplitter (200 words, 20 overlap) → [SentenceTransformersDocumentEmbedder, dense only] → DocumentWriter → InMemoryDocumentStore

- BM25: `InMemoryBM25Retriever`
- Dense: `InMemoryEmbeddingRetriever`
- Total chunks stored: 371
- top_k = 3 for both retrievers

## Files

| File | Purpose |
|------|---------|
| `indexing.py` | BM25 indexing pipeline |
| `search_bm25.py` | BM25 search over 10 questions |
| `indexing_dense.py` | Indexing with embeddings (dense) |
| `compare_retrieval.py` | Runs both retrievers on the same 10 questions and scores them |
| `comparison_results.txt` | Full output of the comparison |
| `comparison_output.png` | Output screenshot |

## How to run

```
python W8D3-haystack\indexing_dense.py
python W8D3-haystack\compare_retrieval.py 
python W8D3-haystack\reader.py


| `reader.py` | BM25 retrieval + extractive Reader |
| `reader_results.txt` | Reader answers |
| `reader_output.png` | Reader screenshot |
```

## Evaluation method

Each of the 10 questions has one expected source PDF. Precision@3 = how many of the top 3 retrieved chunks come from the expected PDF.

## Results

| # | Question | BM25 | Dense |
|---|----------|------|-------|
| 1 | What is the Transformer architecture? | 2/3 | 3/3 |
| 2 | What is self-attention? | 3/3 | 2/3 |
| 3 | How does multi-head attention work? | 3/3 | 3/3 |
| 4 | How does BERT use masked language modeling? | 3/3 | 3/3 |
| 5 | What is the next sentence prediction task in BERT? | 3/3 | 3/3 |
| 6 | What is retrieval-augmented generation? | 3/3 | 3/3 |
| 7 | How many parameters does GPT-3 have? | 1/3 | 3/3 |
| 8 | What is few-shot learning in GPT-3? | 3/3 | 3/3 |
| 9 | What is a residual learning framework? | 3/3 | 3/3 |
| 10 | What is the degradation problem in deep networks? | 3/3 | 3/3 |
| | **Overall precision@3** | **27/30 = 0.90** | **29/30 = 0.97** |

## Observations

- Dense retrieval scored higher overall (0.97 vs 0.90).
- BM25 struggled on "How many parameters does GPT-3 have?" (1/3). It matched common words like "parameters" in BERT chunks, while dense retrieval understood the question meaning and found the GPT-3 chunks.
- BM25 did better on "What is self-attention?" (3/3 vs 2/3). The exact keyword "self-attention" appears often in the Transformer paper, but dense also returned a BERT chunk about self-attention heads.
- Both methods did equally well on questions with distinctive keywords (BERT, ResNet, RAG).
- Limitation: precision here only checks the source PDF, not whether the chunk really answers the question. A manual check of chunk content is still needed.  


## Reader

Pipeline: BM25 retriever (top 3) → TransformersExtractiveReader (`deepset/roberta-base-squad2-distilled`). Extra package: `transformers-haystack`. Retrieval code is reused from W7D2.

Manual check of 10 answers: 4 correct, 1 partial, 5 wrong.

- Correct: multi-head attention, masked language modeling, residual learning, degradation problem.
- Partial: retrieval-augmented generation (answered only "RAG").
- Wrong: Transformer architecture, self-attention (returned `<pad>` tokens), next sentence prediction, GPT-3 parameters, few-shot learning.
- Some wrong answers had high scores (about 0.7), so the score alone is not reliable.  

## Deployment (Railway)

Live docs: https://ai-mlinternship-production.up.railway.app/docs

- API: `api.py` (FastAPI, BM25 only, to keep the deployment light)
- Root directory: `/W8D3-haystack`
- Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
- The 5 PDFs are downloaded from arXiv at startup
- Evidence: `api_output.png` (local), `railway_output.png` (deployed)  

## Testing
Run: `python -m pytest W8D3-haystack/test_api.py -v`

4 tests cover the health check, search results, a missing query and an empty query.

## Code review
- Added a minimum query length to reject empty searches.
- Added a 30-second timeout to the PDF downloads.
- CIA review is pending because the tool was not working.