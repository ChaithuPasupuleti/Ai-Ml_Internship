# W9D2: CrewAI tools (web search and code execution)

Researcher, Writer and Reviewer agents on qwen2.5:3b (CPU).

## Files
- `tools_crew.py`: agents with web search and Python execution tools
- `final_crew.py`: retries the search and adds the real source links

## Run
Use Python 3.12 with crewai and ddgs installed, and the `qwen-cpu` Ollama model.

    python final_crew.py

## Safety
Code is shown and needs a `y` before it runs. It runs in a separate process with a 20 second limit, which is not a security sandbox.

## Problems found and fixes
- The model invented links (source1.com): Python now removes them and lists the real search results.
- The model wrote wrong EMI formulas: the exact code is now given in the task. Result: 10623.52.
- The search sometimes returned no results: it now retries 3 times.

## Limitations
- The facts are based on search snippets and are not verified against each link.
- CIA reviews: auto-running code and the CI bypass were rejected for safety.