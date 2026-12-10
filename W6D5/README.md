# W6D5: Week 6 Project - Document Chatbot with LangChain

A LangChain project with three parts: a basic chain, conversation memory, and a two-tool agent. All of it runs locally with Ollama.

## Files
| File | What it does |
|------|--------------|
| task1_chain.py | Chain: PromptTemplate -> Ollama LLM -> OutputParser, tested with 5 inputs |
| task2_memory.py | Adds ConversationBufferMemory, verified across 5 turns |
| task3_agent.py | Agent with 2 tools (web search stub + calculator), run on 3 tasks |
| task1_output.png, task2_output.png, task3_output.png | Output screenshots |
| cia_review_*.png | CIA (Full Stack Mentor Mode) review screenshots |

## Setup
1. Install Ollama and pull the model: `ollama pull <your-model-name>`
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install the packages:
   ```
   pip install langchain langchain-community
   ```

## Run
```
python task1_chain.py
python task2_memory.py
python task3_agent.py
```

## Results
- Task 1: the chain gave a clear explanation for all 5 inputs (machine learning, recursion, REST API, overfitting, vector database).
- Task 2: the memory kept the conversation history; in turns 4 and 5 the model recalled the user's name and what they are studying.
- Task 3: the agent completed 3 tasks using the correct tools.

## Notes
- The web search tool is a stub that returns a fixed response.
- LangChain shows deprecation warnings for ConversationBufferMemory and ConversationChain. They still work in the installed version.