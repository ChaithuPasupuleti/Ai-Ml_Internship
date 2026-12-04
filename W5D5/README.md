# W5D5: Local Q&A Bot - Ollama

## What I did
- Installed Ollama and pulled llama3.2:3b and qwen2.5:3b
- Wrote `ollama_chat.py` (custom system prompt, 5 test prompts)
- Wrote `compare_models.py` (same 3 questions on both models)
- Ran on CPU (`num_gpu: 0`) because GPU output was garbled

## Model comparison

| Question | llama3.2:3b | qwen2.5:3b |
|---|---|---|
| What is Python? | Longer answer, more detail | Shorter, to the point |
| List vs tuple | Also explained brackets [] vs () | Short, clear definition only |
| What is machine learning? | Explained training and automation | Short, one clear definition |

## Conclusion
llama3.2:3b gives longer, more detailed answers. qwen2.5:3b gives shorter, more direct answers. Both followed the system prompt and were accurate.

## Evidence
- `output_screenshot.png`
- `comparison_screenshot.png`