# W9D4: CrewAI + LangChain - Hybrid Agent Systems

Covers the LangChain tasks (reused from my W6D3 work).

- task1_chain.py: PromptTemplate -> Ollama LLM -> OutputParser, 5 inputs
- task2_memory.py: ConversationBufferMemory over 5 turns
- task3_agent.py: agent with web search stub and calculator, 3 tasks

## Observations
- Memory recalled my name and studies.
- The model made up some facts (hallucination).
- The agent hit a parsing error in task 3, retried and finished.