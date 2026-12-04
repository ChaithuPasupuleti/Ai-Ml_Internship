import ollama

original = open("context.txt", encoding="utf-8").read()
compressed = open("compressed.txt", encoding="utf-8").read()

questions = [
    "What is a token and roughly how many characters is it?",
    "Name the five techniques for reducing LLM cost.",
    "How does a semantic cache decide to return a stored answer?",
]

def ask(context, q):
    r = ollama.chat(
        model="llama3.2:3b",
        messages=[{"role": "user",
                   "content": f"Context:\n{context}\n\nQuestion: {q}\nAnswer briefly."}],
        options={"num_gpu": 0},
    )
    return r["message"]["content"]

with open("quality_results.txt", "w", encoding="utf-8") as f:
    for q in questions:
        a1 = ask(original, q)
        a2 = ask(compressed, q)
        f.write(f"Q: {q}\n\nORIGINAL:\n{a1}\n\nCOMPRESSED:\n{a2}\n\n{'='*60}\n\n")
        print("Done:", q)