import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app  # noqa: E402

client = app.test_client()


def test_index_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert b"fictional" in r.data.lower()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_api_ask_answered_with_citations():
    r = client.post("/api/ask", json={"question": "When are approved invoices paid?"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "answered" and body["citations"]


def test_api_ask_low_confidence():
    r = client.post("/api/ask", json={"question": "Explain quantum chromodynamics please"})
    assert r.status_code == 200
    assert r.get_json()["status"] == "needs_review"


def test_api_ask_malformed():
    assert client.post("/api/ask", json={}).status_code == 400
    assert client.post("/api/ask", data="not json", content_type="text/plain").status_code == 400
    assert client.post("/api/ask", json={"question": ""}).status_code == 400
    assert client.post("/api/ask", json={"question": 123}).status_code == 400


def test_api_docs_lists_fictional_corpus():
    body = client.get("/api/docs").get_json()
    assert len(body["documents"]) == 8
    assert "fictional" in body["note"].lower()
