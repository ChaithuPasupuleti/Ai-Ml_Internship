"""Tests for the Haystack BM25 search API."""
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    """The API is up and the documents are indexed."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["chunks"] > 0


def test_search_returns_results():
    """A search returns 1 to 3 results with the expected fields."""
    response = client.get("/search", params={"q": "What is attention?"})
    assert response.status_code == 200
    results = response.json()
    assert 1 <= len(results) <= 3
    assert {"source", "score", "text"} <= results[0].keys()


def test_search_without_query():
    """A missing query is rejected."""
    response = client.get("/search")
    assert response.status_code == 422


def test_search_empty_query():
    """An empty query is rejected."""
    response = client.get("/search", params={"q": ""})
    assert response.status_code == 422