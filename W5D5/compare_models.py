import ollama

MODELS = ["llama3.2:3b", "qwen2.5:3b"]
SYSTEM_PROMPT = "You are a helpful tutor. Answer in 2-3 simple sentences."

questions = [
    "What is Python?",
    "What is the difference between a list and a tuple?",
    "What is machine learning?",
]

for q in questions:
    print("Q:", q)
    for m in MODELS:
        response = ollama.chat(
            model=m,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
            ],
            options={"num_gpu": 0},  # run on CPU
        )
        print(f"[{m}]", response["message"]["content"])
        print()
    print("=" * 40)