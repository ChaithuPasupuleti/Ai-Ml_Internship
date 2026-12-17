# W7D4: llama3.2:3b vs qwen2.5:3b

Both models were run locally with Ollama on CPU, on the same 3 questions.

## Question 1: What is RAG?
- **llama3.2:3b:** Did not know the AI meaning. It listed unrelated things (Raggedy Ann, Red Adair Group, a bike ride) and asked for more context.
- **qwen2.5:3b:** Correctly said RAG is Retrieval-Augmented Generation and explained how retrieval and generation work together.

## Question 2: Explain what an embedding is in simple words.
- **llama3.2:3b:** Correct answer, with a simple map analogy and a "cat" example.
- **qwen2.5:3b:** Correct answer, using a dictionary analogy where each word gets a number.

## Question 3: Why is running an LLM locally useful?
- **llama3.2:3b:** Gave a longer numbered list of 10 reasons (faster inference, lower latency, security, data privacy, cost, customization, offline use, edge computing, hybrid approach), ending with a short summary.
- **qwen2.5:3b:** Gave a long, numbered list of benefits (consistency, debugging, customization, security).

## Summary
- qwen2.5:3b was better on technical AI terms such as RAG.
- llama3.2:3b explained simple concepts clearly but misread the acronym.
- Both ran fully offline on a local machine.