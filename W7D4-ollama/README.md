# W7D4: LlamaIndex + Ollama — Local RAG

Local LLM inference with Ollama, using llama3.2:3b and qwen2.5:3b.

## What I did
1. Installed Ollama and pulled `llama3.2:3b` and `qwen2.5:3b`.
2. Ran the first local inference from the terminal.
3. Built `ollama_chat.py`, which calls the Ollama API with a custom system prompt and tests 5 prompts.
4. Built `compare_models.py`, which asks both models the same 3 questions and saves the answers.
5. Documented the differences in `comparison_notes.md`.

## Files
- `ollama_chat.py`: custom system prompt, 5 test prompts
- `compare_models.py`: llama3.2:3b vs qwen2.5:3b on 3 questions
- `comparison_output.txt`: raw answers from both models
- `comparison_notes.md`: differences between the models

## How to run
```
pip install ollama
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
python ollama_chat.py
python compare_models.py
```

## Key finding
qwen2.5:3b correctly explained "RAG" as Retrieval-Augmented Generation. llama3.2:3b misread the acronym. Both models ran fully offline on CPU.

## Output evidence
Screenshots of the terminal output are attached to the PR.