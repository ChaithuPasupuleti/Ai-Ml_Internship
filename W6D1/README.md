# W6D1: LangChain Fundamentals - Chains & Prompts

Hands-on LangChain tasks using a local LLM (Ollama, `llama3.2:3b`).

## Setup

```
pip install langchain langchain-community langchain-ollama langchain-core
ollama pull llama3.2:3b
```

The scripts use `num_gpu=0`, so they run on CPU.

## Files

| File | Task | Description |
|------|------|-------------|
| `chain_basic.py` | Task 1 | PromptTemplate -> OllamaLLM -> StrOutputParser, tested with 5 topics |
| `memory_chain.py` | Task 2 | Full conversation buffer memory, verified across 5 turns |
| `agent_tools.py` | Task 3 | Agent with 2 tools (web search stub + calculator), 3 tasks |

## How to run

```
python chain_basic.py
python memory_chain.py
python agent_tools.py
```

## Task details

### Task 1: Chain
A prompt template takes a `{topic}`, sends it to the Ollama model, and the output parser returns plain text. Tested with: Python lists, REST API, SQL JOIN, Git branch, Neural network.

### Task 2: Memory
`ConversationBufferMemory` is deprecated in current LangChain, so I used its modern equivalent, `RunnableWithMessageHistory` with `InMemoryChatMessageHistory`. It stores every message of the conversation. Over 5 turns the model correctly recalled my name and what I was learning, and 10 messages were stored.

### Task 3: Agent
Two tools are defined with `@tool`:
- `web_search`: stub that returns a fixed result
- `calculator`: evaluates arithmetic, allowing only digits and `+ - * / ( ) .`

The model decides which tool to call, the tool runs, and its result goes back to the model for the final answer.

| Task | Tool used | Result |
|------|-----------|--------|
| Latest stable Python version | web_search | Python 3.13 |
| 123 * 456 | calculator | 56088 |
| Python version, then 3.13 * 10 | web_search + calculator | 31.30 |

## Output evidence
- `chain_output.png`
- `memory_output.png`
- `agent_output.png`

## Notes
- CIA (Full Stack Mentor Mode) reviewed all three scripts. I added a `main` guard, error handling and docstrings.
- The CIA's suggested `AgentExecutor` code was not used because it was missing a required prompt argument. I kept my own tool-calling loop.
- The calculator uses `eval` with restricted characters and no builtins. This is fine for a demo, but a real project should use a safe parser like `simpleeval`.