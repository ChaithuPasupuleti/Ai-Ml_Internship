import ollama

MODEL = "llama3.2:3b"
SYSTEM_PROMPT = "You are a helpful tutor. Answer in 2-3 simple sentences."

prompts = [
    "What is Python?",
    "What is a list in Python?",
    "Explain what an API is.",
    "What is the difference between a list and a tuple?",
    "What is machine learning?",
]

for p in prompts:
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": p},
        ],
        options={"num_gpu": 0},  # run on CPU
    )
    print("Q:", p)
    print("A:", response["message"]["content"])
    print("-" * 40)