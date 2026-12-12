import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag import OpsAssistant, OptionalLLMRewriter, chunk_document, tokenize  # noqa: E402

A = OpsAssistant()


def test_corpus_loaded():
    assert len({c.doc for c in A.chunks}) == 8
    assert len(A.chunks) >= 24


def test_chunking_splits_headings_and_bullets():
    chunks = chunk_document("demo", "# Title\n## One\n" + "Alpha beta gamma delta epsilon zeta. " * 3 +
                            "\n## Two\n- " + "Eta theta iota kappa lambda mu nu. " * 3)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "demo#1"


def test_tokenize_drops_stopwords():
    assert tokenize("What is the SLA?") == ["sla"]


def test_retrieval_finds_sla_doc():
    hits = A.retrieve("when do we post an SLA breach warning", k=3)
    assert hits and hits[0][0].doc == "sla-escalation"


def test_retrieval_finds_invoice_doc():
    hits = A.retrieve("who approves a vendor invoice above the limit", k=3)
    assert hits and hits[0][0].doc == "vendor-invoice"


def test_answer_has_citation_marker_and_source():
    r = A.answer("Within how many business hours must a ticket get a first human response?")
    assert r["status"] == "answered"
    assert r["citations"] and r["citations"][0]["doc"] == "sla-escalation"
    assert f"[{r['citations'][0]['chunk_id']}]" in r["answer"]
    assert "human approval" in r["message"].lower()


def test_answer_is_extractive_from_corpus():
    r = A.answer("Where do passwords and API keys go?")
    assert r["status"] == "answered"
    assert "vault" in r["answer"].lower()


def test_low_confidence_refusal():
    r = A.answer("What is the capital city of France and its population?")
    assert r["status"] == "needs_review"
    assert r["answer"] is None


def test_gibberish_refusal():
    r = A.answer("zxqw vbnm kjhg qwertyuiop")
    assert r["status"] == "needs_review"
    assert r["answer"] is None


def test_empty_and_malformed_input():
    for bad in ["", "   ", None, 42, ["x"]]:
        r = A.answer(bad)
        assert r["status"] == "invalid" and r["answer"] is None


def test_overlong_input_rejected():
    assert A.answer("sla " * 600)["status"] == "invalid"


def test_llm_stub_disabled():
    stub = OptionalLLMRewriter()
    assert stub.enabled is False
    try:
        stub.rewrite("x")
        raise AssertionError("should raise")
    except NotImplementedError:
        pass


def test_eval_set_size_and_labels():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "eval_questions.json")
    qs = json.load(open(path))
    assert len(qs) >= 40
    assert all(q["question"] and q["expected_doc"] for q in qs)
