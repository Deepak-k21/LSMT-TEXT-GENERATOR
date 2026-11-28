import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from lstm_textgen import app as app_module
from lstm_textgen.train import train


@pytest.fixture
def client(tiny_config, monkeypatch):
    summary = train(tiny_config.update(epochs=1))
    monkeypatch.setenv("LSTM_TEXTGEN_CHECKPOINT", summary["checkpoint"])
    monkeypatch.setenv("LSTM_TEXTGEN_DEVICE", "cpu")
    app_module.get_generator.cache_clear()
    yield TestClient(app_module.app)
    app_module.get_generator.cache_clear()


def test_index_and_health(client):
    assert "LSTM Text Generator" in client.get("/").text
    assert client.get("/health").json()["status"] == "ok"


def test_generate(client):
    r = client.post("/generate", json={"prompt": "the", "length": 25, "seed": 0})
    assert r.status_code == 200
    assert r.json()["text"].startswith("the")


def test_validation(client):
    assert client.post("/generate", json={"length": 0}).status_code == 422


def test_missing_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("LSTM_TEXTGEN_CHECKPOINT", str(tmp_path / "nope.pt"))
    app_module.get_generator.cache_clear()
    r = TestClient(app_module.app).post("/generate", json={})
    assert r.status_code == 503
    app_module.get_generator.cache_clear()
