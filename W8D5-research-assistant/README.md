# W8D5: Local AI Research Assistant

Answers questions from local documents using models that run on the laptop (CPU).

## Files
- `research.py`: LangGraph flow (retrieve, then answer)
- `crew.py`: CrewAI researcher and writer agents, using the same document search
- `evaluate.py`: Ragas scores, logged to MLflow
- `test_research.py`: test for the empty-context case

## Run
Use Python 3.12.

    pip install -r requirements.txt
    ollama pull qwen2.5:3b
    ollama pull nomic-embed-text
    ollama create qwen-cpu -f Modelfile
    python research.py
    python crew.py
    python evaluate.py
    python -m pytest test_research.py -v

## Results (one test question)
| Metric | Before prompt fix | After |
|---|---|---|
| Faithfulness | 0.00 | 1.00 |
| Answer relevancy | 0.00 | 0.00 |

## Limitations
- The answer is on topic but relevancy stays 0.00. A small local judge model is a likely cause (not verified).
- Only one question and a very small document were tested.

## Next improvements
- Test more questions and larger documents
- Use a stronger judge model
- Run the agents as a node inside the LangGraph flow