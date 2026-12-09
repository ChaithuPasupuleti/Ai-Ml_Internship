# W6D3: LangChain Tools & Agents

Build and test a LangChain chain with memory and a two-tool agent, using Ollama (local LLMs).

## Files

| File | Description |
|------|-------------|
| `task1_chain.py` | Chain: PromptTemplate → Ollama LLM → OutputParser, tested with 5 inputs |
| `task2_memory.py` | Chain with ConversationBufferMemory, history checked across 5 turns |
| `task3_agent.py` | ReAct agent with 2 tools (WebSearch stub + Calculator), run on 3 tasks |
| `task1_output.png`, `task2_output.png`, `task3_output_*.png` | Output screenshots |

## Setup

```bash
pip install langchain langchain-ollama langchain-community
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
```

Ollama runs on CPU (`num_gpu=0`).

## How to run

```bash
python W6D3/task1_chain.py
python W6D3/task2_memory.py
python W6D3/task3_agent.py
```

## Task details

**Task 1: Chain.** A PromptTemplate takes a `{topic}`, sends it to `llama3.2:3b`, and StrOutputParser returns clean text. Tested with 5 different topics.

**Task 2: Memory.** ConversationBufferMemory stores every turn. In turns 4 and 5 the model correctly recalls the name and studies given in turns 1 to 3.

**Task 3: Agent.** A ReAct agent (`qwen2.5:3b`) with two tools:
- `WebSearch`: stub that returns a fixed fact
- `Calculator`: evaluates math expressions

Results of the 3 tasks:

| Task | Result |
|------|--------|
| What is 25 * 4 + 10? | 110 |
| Who created Python and in which year? | Guido van Rossum, 1991 |
| Search who created Python, then calculate 2026 minus that year | 35 |

## Challenges and fixes

- `llama3.2:3b` kept looping in the agent and did not give a Final Answer, so the agent uses `qwen2.5:3b`.
- The model sent inputs like `expression=25*4+10`, so a `clean()` helper strips the prefix before the tool runs.
- Stop sequences were added to the agent so the model stops after `Action Input`.

## Viva notes

- **LangChain chain vs single LLM call:** a chain connects several steps (prompt → model → parser) into one reusable pipeline, while a single call just sends one prompt.
- **What LangChain Memory solves:** LLMs are stateless, so memory stores past turns and adds them to each new prompt.
- **ReAct pattern:** the agent repeats Thought → Action → Observation until it can give a Final Answer.

## Git

- Branch: `feat/aiml-W6-chaithanya`
- Commits: chain, memory, agent