import ollama

MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = (
    "You are a helpful AI tutor. "
    "Answer in 2-3 simple sentences."
)

prompts = [
    "What is RAG?",
    "What is a vector database?",
    "What is an embedding?",
    "What is LlamaIndex used for?",
    "Why run an LLM locally?",
]

for i, prompt in enumerate(prompts, 1):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        options={"num_gpu": 0},
    )
    print(f"\n--- Prompt {i}: {prompt}")
    print(response["message"]["content"])