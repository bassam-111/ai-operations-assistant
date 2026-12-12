"""Labelled retrieval eval. Run: python eval.py
Writes eval_results.json with measured hit@1, hit@3 and citation
correctness over data/eval_questions.json. No numbers are hard-coded.
"""
import json
import os

from rag import OpsAssistant

BASE = os.path.dirname(os.path.abspath(__file__))


def run_eval():
    with open(os.path.join(BASE, "data", "eval_questions.json"), encoding="utf-8") as fh:
        questions = json.load(fh)
    assistant = OpsAssistant()
    hit1 = hit3 = citation_ok = answered = 0
    rows = []
    for item in questions:
        hits = assistant.retrieve(item["question"], k=3)
        docs = [c.doc for c, _ in hits]
        result = assistant.answer(item["question"])
        is_hit1 = bool(docs) and docs[0] == item["expected_doc"]
        is_hit3 = item["expected_doc"] in docs
        # Citation correct: answered, first citation is the expected doc,
        # and its marker actually appears in the answer text.
        cite_ok = bool(
            result["status"] == "answered" and result["citations"]
            and result["citations"][0]["doc"] == item["expected_doc"]
            and f"[{result['citations'][0]['chunk_id']}]" in (result["answer"] or "")
        )
        hit1 += is_hit1; hit3 += is_hit3; citation_ok += cite_ok
        answered += result["status"] == "answered"
        rows.append({"question": item["question"], "expected_doc": item["expected_doc"],
                     "retrieved_docs": docs, "hit_at_1": is_hit1, "hit_at_3": is_hit3,
                     "citation_correct": cite_ok, "status": result["status"],
                     "confidence": result["confidence"]})
    n = len(questions)
    summary = {"questions": n, "corpus_documents": len({c.doc for c in assistant.chunks}),
               "corpus_chunks": len(assistant.chunks),
               "hit_at_1": round(hit1 / n, 4), "hit_at_3": round(hit3 / n, 4),
               "citation_correctness": round(citation_ok / n, 4),
               "answered_rate": round(answered / n, 4),
               "method": "TF-IDF cosine retrieval, extractive answers, fictional SOP corpus"}
    out = {"summary": summary, "rows": rows}
    with open(os.path.join(BASE, "eval_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_eval()
