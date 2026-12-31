"""Run the crew, remove model-written links and add the real search links."""
import re
import time

from ddgs import DDGS

import tools_crew as tc

links = []

# The small model kept writing a wrong EMI formula, so we provide the code.
EMI_CODE = "r = 0.10/12; n = 60; print(round(500000*r*(1+r)**n / ((1+r)**n - 1), 2))"


class RecordingSearch:
    """Search with retries and remember the links returned."""

    def text(self, query, max_results=5):
        for attempt in range(1, 4):
            try:
                results = DDGS().text(query, max_results=max_results)
                links.extend(r["href"] for r in results)
                print(f"FOUND {len(results)} LINKS")
                return results
            except Exception as error:
                print(f"SEARCH ERROR (try {attempt}): {error}")
                time.sleep(5)
        raise SystemExit("Search failed. Wait a few minutes and run again.")


tc.DDGS = RecordingSearch
tc.review_task.description = (
    "First, call run_python with exactly this code, without changing it:\n"
    f"{EMI_CODE}\n"
    "Then remove unsupported statements from the summary and add the EMI result "
    "as an example."
)

answer = str(tc.crew.kickoff())
answer = re.sub(r"\(Source:[^\n]*|\[[^\]]*\]\([^)]*\)|https?://\S+", "", answer)
sources = "\n".join(dict.fromkeys(links))
final = f"{answer}\n\nSources returned by the search:\n{sources}"
(tc.HERE / "output.txt").write_text(final, encoding="utf-8")
print("\nFINAL ANSWER:\n", final)