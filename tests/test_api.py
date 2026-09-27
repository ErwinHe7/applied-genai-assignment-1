"""Integration tests: these use the installed model, not mocked vectors."""

import math

import numpy as np
import pytest
import spacy
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    # The context manager runs FastAPI's startup and shutdown lifespan.
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def reference_model():
    # Load the normal pipeline independently to check against actual spaCy output.
    return spacy.load("en_core_web_md")


@pytest.mark.parametrize("word", ["apple", "banana", "cat"])
def test_embedding_matches_pretrained_model(client, reference_model, word):
    response = client.get("/embedding", params={"word": word})
    assert response.status_code == 200
    data = response.json()
    assert data["word"] == word
    assert data["model"] == "en_core_web_md"
    assert data["dimensions"] == 300
    assert data["has_vector"] is True
    assert len(data["embedding"]) == 300
    assert all(math.isfinite(value) for value in data["embedding"])
    assert any(value != 0 for value in data["embedding"])
    expected = reference_model(word).vector
    np.testing.assert_allclose(data["embedding"], expected, rtol=1e-7, atol=1e-7)


def test_normalizes_case_and_surrounding_whitespace(client):
    normalized = client.get("/embedding", params={"word": "apple"}).json()
    response = client.get("/embedding", params={"word": "  APPLE  "})
    assert response.status_code == 200
    assert response.json() == normalized


@pytest.mark.parametrize("word", ["", "   ", "two words", "apple!", "!!!", "123", "apple2", "a" * 65])
def test_rejects_invalid_input(client, word):
    response = client.get("/embedding", params={"word": word})
    assert response.status_code == 422
    assert "detail" in response.json()


def test_requires_query_word(client):
    assert client.get("/embedding").status_code == 422


def test_unknown_word_returns_404(client, reference_model):
    word = "zzzxqvnonexistentwordqzxzz"
    assert reference_model.vocab[word].has_vector is False
    response = client.get("/embedding", params={"word": word})
    assert response.status_code == 404
    assert "No pretrained vector" in response.json()["detail"]


def test_health_and_documentation(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "en_core_web_md", "dimensions": 300}
    assert client.get("/").json()["documentation"] == "/docs"
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/embedding" in schema["paths"]
