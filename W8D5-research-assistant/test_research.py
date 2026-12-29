"""Test the LangGraph flow without calling the model."""
from research import build_graph


class EmptyStore:
    def similarity_search(self, query, k=3):
        return []


def test_no_context_gives_dont_know():
    result = build_graph(EmptyStore()).invoke({"question": "What is AI?"})
    assert "don't know" in result["answer"]
    