# AI Operations Assistant

Local-first retrieval-augmented question answering over operations SOPs.
Built by Bassam Zafar (Operations Executive, BS Artificial Intelligence,
COMSATS University Islamabad) as an honest RAG MVP: it shows the full
retrieval pipeline — chunking, indexing, retrieval, cited extractive
answers, low-confidence refusal, and a labelled evaluation — without
pretending to be an LLM product.

## What it actually is

- **Corpus:** 8 fictional SOPs/runbooks written for this demo
  (SLA escalation, vendor invoices, client onboarding, follow-up cadence,
  incident handover, deadline triage, refunds, data handling), split into
  32 chunks by heading and paragraph. No real client data anywhere.
- **Retrieval:** TF-IDF + cosine similarity, standard-library Python only.
  This is **not** embeddings and **not** an LLM. No API key, no external
  calls, runs fully offline.
- **Answers:** extractive — sentences copied from the top retrieved chunks,
  each followed by a citation marker like `[sla-escalation#2]`, with the
  source document, heading, score, and snippet returned alongside.
- **Refusal:** if the best retrieval score is below the confidence
  threshold (0.20), the assistant returns `needs_review` and no answer,
  instead of guessing. A human reviews those questions.
- **Human approval:** every answer is labelled as requiring human approval
  before anyone acts on it. Nothing is auto-sent anywhere.
- **Optional LLM:** an `OptionalLLMRewriter` stub exists and is disabled by
  default; it reads no key and makes no network call.

## Measured evaluation

`eval.py` runs 48 labelled questions (`data/eval_questions.json`), each
with an expected source document, and writes `eval_results.json`.
Measured on this corpus (rerun it yourself — no numbers are hard-coded):

| Metric | Result |
| --- | --- |
| Questions | 48 |
| Corpus | 8 documents, 32 chunks |
| Retrieval hit@1 | 0.9375 |
| Retrieval hit@3 | 1.0000 |
| Citation correctness | 0.9375 |
| Answered rate | 1.0000 |

Citation correctness means: answered, first citation is the expected
document, and its marker appears in the answer text. These numbers are
on a small, clean, fictional corpus with questions written against it —
expect much lower scores on real, messy SOPs. That gap is the point of
publishing the eval instead of a marketing claim.

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # Flask only; core is stdlib
.venv/bin/pip install -r requirements-dev.txt  # adds pinned pytest for tests
.venv/bin/python app.py                     # http://127.0.0.1:5000
.venv/bin/python cli.py "when do we escalate an SLA breach?"
.venv/bin/python eval.py                    # regenerates eval_results.json
.venv/bin/python -m pytest -q               # 19 tests
```

JSON API:

```bash
curl -X POST http://127.0.0.1:5000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Who approves a vendor invoice above the limit?"}'
```

`GET /api/docs` lists the corpus; `GET /health` returns chunk count.
Malformed requests return HTTP 400; low-confidence questions return
HTTP 200 with `"status": "needs_review"` and no answer.

## Architecture

```
corpus/*.md ──chunk by heading/paragraph──▶ TF-IDF index (rag.py)
question ──tokenize──▶ cosine retrieval top-3 ──▶ confidence gate (0.20)
   ├─ below gate ─▶ needs_review, no answer, human takes over
   └─ above gate ─▶ extractive sentences + [doc#chunk] citations
app.py  Flask UI + /api/ask JSON API      cli.py  terminal interface
eval.py labelled retrieval/citation eval  tests/  retrieval, citation,
        refusal, malformed input, API
```

## Limitations

- TF-IDF matches words, not meaning: paraphrases with no shared vocabulary
  will miss, and the refusal gate is a single tuned threshold.
- Extractive answers can stitch sentences from two chunks; they are not
  summarised or reasoned over, and can read awkwardly.
- Corpus and eval questions are fictional and small; metrics do not
  transfer to production SOPs.
- No authentication, no persistence, no multi-user support — a local demo,
  not a production service.
- Next steps if this were real: embedding retrieval with a local model,
  a larger held-out eval set written by ops staff, per-document access
  control, and answer feedback logging for the needs-review queue.

## Licence

MIT — see `LICENSE`.
