# W9D3: Research crew (multi-agent pipeline)

Researcher, Writer and Reviewer agents run in order on qwen2.5:3b (CPU).

## Run
Use Python 3.12 with crewai and ddgs installed, and the `qwen-cpu` Ollama model.

    python pipeline.py
    python pipeline.py --search

## Design decisions
- Python runs the web search, so the model cannot skip it.
- Python lists the source links, to avoid invented ones.
- The search retries up to 3 times.

## Improvement with web search
| | Without search | With search |
|---|---|---|
| Sources | None | 5 links |
| Detail | General claims | Speed figure, document checks, alternative data |

## Limitations
- Only search snippets are read, and claims are not verified.
- "50% faster" comes from one search result and should be checked.

## Next improvements
Read the full pages and check each claim against its source.