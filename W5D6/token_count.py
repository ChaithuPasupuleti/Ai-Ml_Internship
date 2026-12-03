import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")

base = "Explain how a local LLM works and why token cost matters. "
sizes = [1, 5, 20, 50, 100]  # how many times to repeat the sentence

print("Prompt | Tokens | Est. input cost (USD, GPT-4o)")
for n in sizes:
    prompt = base * n
    tokens = enc.encode(prompt)
    cost = len(tokens) / 1e6 * 5
    print(f"{n:>6} | {len(tokens):>6} | ${cost:.6f}")