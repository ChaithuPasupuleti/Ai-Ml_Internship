# W9D1: CrewAI research crew

Three agents (Researcher, Writer, Reviewer) run one after another using qwen2.5:3b on CPU.

## Files
- `research_crew.py`: crew without web search
- `search_crew.py`: Researcher also has a DuckDuckGo search tool

## Run
    pip install crewai ddgs
    ollama pull qwen2.5:3b
    ollama create qwen-cpu -f ../W8D5-research-assistant/Modelfile
    python research_crew.py
    python search_crew.py

## Improvement with web search
| | Without search | With search |
|---|---|---|
| Sources | None | 5 links |
| Detail | Generic | Mentions faster decisions, alternative data, home loans, first-time borrowers |

## Limitations
- Only search snippets are read, not full pages, and claims are not verified.
- The Reviewer can miss unsupported words, such as "more fair".
- CIA code review was not done because CIA was not working.