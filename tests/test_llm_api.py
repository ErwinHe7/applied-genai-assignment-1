"""Query the Assignment 5 question-answering endpoints with the real SFT and RL checkpoints."""

from fastapi.testclient import TestClient
import pytest

from app.main import app
from helper_lib.llm import FORMAT_PREFIX, FORMAT_SUFFIX

QUESTIONS = ["What is the capital of France?", "Give three tips for staying healthy.",
             "Describe the color blue.", "Why is exercise important?"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_model_metadata(client):
    r = client.get("/llm/model")
    assert r.status_code == 200
    body = r.json()
    assert body["required_format"] == {"starts_with": FORMAT_PREFIX, "ends_with": FORMAT_SUFFIX}
    assert set(body["checkpoint_sha256"]) == {"rl", "sft"}
    assert body["rl_training"]["after_rl"]["format_compliance"] > body["rl_training"]["before_rl"]["format_compliance"]


def test_rl_model_answers_in_the_required_format(client):
    answers = []
    for i, q in enumerate(QUESTIONS):
        r = client.post("/llm/answer", json={"question": q, "seed": i, "num_answers": 4})
        assert r.status_code == 200
        body = r.json()
        assert body["variant"] == "rl" and body["question"] == q
        answers += body["answers"]
    for a in answers:
        assert a["follows_format"] == (a["answer"].startswith(FORMAT_PREFIX) and a["answer"].endswith(FORMAT_SUFFIX)
                                       and len(a["answer"][len(FORMAT_PREFIX):-len(FORMAT_SUFFIX)].split()) >= 3)
    assert sum(a["follows_format"] for a in answers) / len(answers) >= 0.75


def test_rl_beats_sft_on_format(client):
    rl = sft = 0
    for i, q in enumerate(QUESTIONS):
        r = client.post("/llm/compare", json={"question": q, "seed": 100 + i, "num_answers": 4}).json()
        rl += sum(a["follows_format"] for a in r["after_rl"]["answers"])
        sft += sum(a["follows_format"] for a in r["before_rl"]["answers"])
    assert rl > sft


def test_same_seed_same_answers(client):
    body = {"question": QUESTIONS[0], "seed": 42, "num_answers": 2}
    assert client.post("/llm/answer", json=body).json() == client.post("/llm/answer", json=body).json()


def test_get_endpoint_and_sft_variant(client):
    r = client.get("/llm/answer", params={"question": "What is AI?", "model": "sft", "seed": 1})
    assert r.status_code == 200 and r.json()["variant"] == "sft"


@pytest.mark.parametrize("payload", [
    {"question": ""}, {"question": "   "}, {"question": "x" * 301}, {"question": "Hi", "model": "gpt4"},
    {"question": "Hi", "num_answers": 9}, {"question": "Hi", "temperature": 0}, {"question": "Hi", "seed": -1},
])
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/llm/answer", json=payload).status_code == 422
