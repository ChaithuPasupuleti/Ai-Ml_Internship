import ollama

MODELS = ["llama3.2:3b", "qwen2.5:3b"]

questions = [
    "What is RAG?",
    "Explain what an embedding is in simple words.",
    "Why is running an LLM locally useful?",
]

with open("comparison_output.txt", "w", encoding="utf-8") as f:
    for q in questions:
        header = f"\n=== Question: {q} ==="
        print(header)
        f.write(header + "\n")
        for model in MODELS:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": q}],
                options={"num_gpu": 0},
            )
            answer = response["message"]["content"]
            block = f"\n[{model}]\n{answer}\n"
            print(block)
            f.write(block)