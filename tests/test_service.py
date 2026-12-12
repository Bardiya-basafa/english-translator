"""FastAPI /translate endpoint with a tiny random model (output is noise,
the test checks the contract, not translation quality)."""
import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import tiny_config  # noqa: E402
from src.model import build_model  # noqa: E402
from src.translator import Translator, detect_lang, split_sentences  # noqa: E402


@pytest.fixture
def client(tokenizer):
    from service.main import create_app

    torch.manual_seed(0)
    model = build_model(tiny_config(tokenizer.vocab_size))
    app = create_app(Translator(model, tokenizer, "cpu"))
    with TestClient(app) as c:  # the context manager runs the lifespan
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_translate_auto_detect(client):
    r = client.post("/translate", json={"text": "I want a book today.", "beam_size": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source_lang"] == "en" and body["target_lang"] == "fa"
    assert isinstance(body["translation"], str) and body["beam_size"] == 2

    r = client.post("/translate", json={"text": "من یک کتاب می‌خواهم."})
    assert r.status_code == 200
    assert r.json()["source_lang"] == "fa" and r.json()["target_lang"] == "en"


def test_translate_rejects_bad_requests(client):
    assert client.post("/translate", json={"text": ""}).status_code == 422
    assert client.post("/translate", json={"text": "hi", "source_lang": "de"}).status_code == 422
    assert client.post("/translate", json={"text": "hi", "beam_size": 50}).status_code == 422
    r = client.post("/translate", json={"text": "hi", "source_lang": "en", "target_lang": "en"})
    assert r.status_code == 422


def test_multiline_text_keeps_line_structure(client):
    r = client.post("/translate", json={"text": "I want a book.\n\nWe need water. They buy bread.", "beam_size": 1})
    assert r.status_code == 200
    assert r.json()["translation"].count("\n") == 2


def test_helpers():
    assert detect_lang("سلام دنیا") == "fa"
    assert detect_lang("hello world") == "en"
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert split_sentences("یک. دو؟ سه") == ["یک.", "دو؟", "سه"]
