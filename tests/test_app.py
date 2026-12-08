"""API tests with a stub analyser (no model needed) and a temporary database."""

import pytest

import app.app as webapp


class StubAnalyser:
    def analyse(self, text, explain=True):
        return {"risk_score": 20, "risk_level": "Low", "sentences": 1,
                "types_found": ["Arbitration"], "flags": []}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(webapp, "DB", tmp_path / "h.db")
    monkeypatch.setattr(webapp, "_analyser", StubAnalyser())
    return webapp.app.test_client()


def test_analyse_saves_history(client):
    r = client.post("/api/analyse", json={"text": "Disputes go to arbitration."})
    assert r.status_code == 200 and r.json["risk_score"] == 20
    hist = client.get("/api/history").json
    assert len(hist) == 1 and hist[0]["level"] == "Low"
    item = client.get(f"/api/history/{hist[0]['id']}").json
    assert item["text"] == "Disputes go to arbitration."
    assert client.delete(f"/api/history/{hist[0]['id']}").status_code == 204
    assert client.get("/api/history").json == []


def test_empty_text_rejected(client):
    assert client.post("/api/analyse", json={"text": "  "}).status_code == 400


def test_index_served(client):
    assert b"T&amp;C Risk Analyser" in client.get("/").data
