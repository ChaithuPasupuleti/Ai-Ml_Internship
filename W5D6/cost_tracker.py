import csv, os
from datetime import datetime
import ollama

USD_TO_INR = 95  # change this to today's rate

# price in USD per 1M tokens (from the course page)
PRICES = {
    "gpt-4o":      {"in": 5.00, "out": 15.00},
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
}

LOG = "usage_log.csv"

def cost_inr(model, in_tok, out_tok):
    p = PRICES[model]
    usd = in_tok / 1e6 * p["in"] + out_tok / 1e6 * p["out"]
    return usd * USD_TO_INR

def log_request(question):
    r = ollama.chat(model="llama3.2:3b",
                    messages=[{"role": "user", "content": question}],
                    options={"num_gpu": 0})
    in_tok = r["prompt_eval_count"]
    out_tok = r["eval_count"]
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "question", "input_tokens", "output_tokens",
                        "gpt4o_inr", "gpt4o_mini_inr"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), question,
                    in_tok, out_tok,
                    round(cost_inr("gpt-4o", in_tok, out_tok), 4),
                    round(cost_inr("gpt-4o-mini", in_tok, out_tok), 4)])
    print("Logged:", question, "|", in_tok, "in,", out_tok, "out")

def daily_total():
    today = datetime.now().date().isoformat()
    t4o = tmini = 0.0
    with open(LOG, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["time"].startswith(today):
                t4o += float(row["gpt4o_inr"])
                tmini += float(row["gpt4o_mini_inr"])
    print(f"\nDaily total (INR) -> GPT-4o: Rs {t4o:.4f} | GPT-4o mini: Rs {tmini:.4f}")

if __name__ == "__main__":
    for q in [
        "What is a token?",
        "What is a context window?",
        "What is RAG?",
        "What is semantic caching?",
        "Why are output tokens costly?",
    ]:
        log_request(q)
    daily_total()