# W6D2: LangChain Memory & Conversation History

Hands-on tasks using LangChain with a local Ollama model (`llama3.2:3b`, running on CPU with `num_gpu=0`).

## Files

| File | What it does |
|------|--------------|
| `task1_chain.py` | Chain: PromptTemplate → Ollama LLM → StrOutputParser, tested with 5 topics |
| `task2_memory.py` | Adds ConversationBufferMemory and keeps history across 5 turns |
| `task3_agent.py` | Agent with 2 tools (web search stub + calculator), run on 3 tasks |
| `task1_chain_output.png` | Output screenshot for Task 1 |
| `task2_memory_output.png` | Output screenshot for Task 2 |
| `task3_agent_output.png` | Output screenshot for Task 3 |

## Setup

```
pip install langchain langchain-community langchain-ollama
ollama pull llama3.2:3b
```

## How to run

```
python task1_chain.py
python task2_memory.py
python task3_agent.py
```

## Task summary

1. **Chain:** A prompt template feeds the Ollama LLM, and a string output parser cleans the result. Tested with 5 inputs.
2. **Memory:** Each turn loads the saved history into the prompt, then saves the new question and answer. The bot correctly recalled the name and the topic being learned in later turns.
3. **Agent:** The LLM is bound to two tools. It decides which tool to call, the result is sent back to the model, and it gives a final answer. Run on 3 tasks (calculation, web search, and a calculation with a one-sentence answer).

## Notes

- The web search tool is a stub that returns a fixed result.
- The calculator only allows digits and basic math symbols.
- A small 3b model can sometimes pick the wrong tool, so re-running a task may give a better result.

## Git

- Branch: `feat/aiml-W6-chaithanya`
- Commits: chain, memory, agent, and output screenshots