# AI Operations Assistant

[![Tests](https://img.shields.io/badge/tests-19%20passing-brightgreen)](#validation)
![Python](https://img.shields.io/badge/Python-stdlib%20%2B%20Flask-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/bassam-111/ai-operations-assistant)

A local-first retrieval assistant over fictional operations SOPs. It demonstrates the complete RAG-adjacent pipeline: chunking, indexing, retrieval, cited extractive answers, low-confidence refusal, and a labelled evaluation.

Built by Bassam Zafar (Operations Executive, BS Artificial Intelligence, COMSATS University Islamabad) for operations and AI-automation roles.

## Portfolio case study

**Problem:** operations staff need answers from internal procedures, but an answer can be unsafe if it is uncited or confidently invented.

**Build:** a transparent retrieval system that shows source documents, retrieval scores, and a review state for low-confidence questions. It does not send answers or automatically act.

**Measured result:** on 48 labelled fictional questions, the system achieved 93.75% retrieval hit@1 and 100% hit@3.

**Key limitation:** TF-IDF is not semantic retrieval and the corpus is small. The published evaluation is designed to expose that limitation rather than market a production-ready RAG claim.

## What it actually is

- **Corpus:** 8 fictional operations SOPs, split into 32 chunks
- **Retrieval:** TF-IDF + cosine similarity using Python standard-library code
- **Answers:** extractive sentences followed by citation markers
- **Refusal:** questions below a 0.20 retrieval threshold return `needs_review` and no answer
- **Human review:** every answer is labelled for human approval before action
- **No API dependency:** no LLM API, API key, embeddings service, or external network call

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
python app.py
```

Open `http://127.0.0.1:5000`.

For Linux/macOS, activate with `source .venv/bin/activate`.

CLI example:

```bash
python cli.py "when do we escalate an SLA breach?"
```

## Live demo

**Try it:** https://ai-operations-assistant-43yq.onrender.com (fictional SOPs, nothing stored; free hosting sleeps when idle, first load can take up to about a minute)

## Live demo mode

The app is deploy-ready for a hosted demo (gunicorn via `Procfile`, binds
`0.0.0.0:$PORT` when `PORT` is set) over the same fictional SOP corpus. It
is stateless — nothing you ask is stored — and a free/cheap dyno sleeps
when idle, so the first request after a pause can take up to about a minute to wake.

## Validation

```bash
python eval.py
python -m pytest -q
```

- 19 tests cover retrieval, citation, refusal, malformed input, and API behavior
- `eval.py` regenerates `eval_results.json` from 48 labelled questions
- No metric in the README is a hard-coded claim: rerun the evaluation locally

| Metric | Result |
| --- | --- |
| Questions | 48 |
| Corpus | 8 documents, 32 chunks |
| Retrieval hit@1 | 93.75% |
| Retrieval hit@3 | 100% |
| Citation correctness | 93.75% |
| Answered rate | 100% |

These results use a small, clean, fictional corpus. Real operational data would require a larger held-out evaluation and likely lower scores.

Note on refusal: all 48 evaluation questions are answerable from the corpus (answered rate 100%), so this evaluation does not measure refusal quality. The low-confidence `needs_review` path is covered by unit tests, not by the labelled evaluation; refusal precision/recall on unanswerable questions is unmeasured.

## API

```bash
curl -X POST http://127.0.0.1:5000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Who approves a vendor invoice above the limit?"}'
```

- `POST /api/ask` answers or returns `needs_review`
- `GET /api/docs` lists the corpus
- `GET /health` reports the chunk count
- Malformed requests return HTTP 400

## Architecture

```text
corpus/*.md
  -> chunk by heading and paragraph
  -> TF-IDF index (rag.py)
question
  -> tokenize and cosine retrieval
  -> confidence gate
  -> extractive answer + source citations
  -> human review queue
```

## Limitations

- TF-IDF matches words, not meaning
- Paraphrases with no shared vocabulary can miss relevant SOPs
- Extractive answers can read awkwardly or combine chunks
- The corpus and evaluation are fictional and small
- No authentication, persistence, or multi-user access control
- This is a local demonstrator, not a production service

## Roadmap

1. Embedding retrieval with a local model
2. Larger held-out evaluation written by operations staff
3. Per-document access control
4. Human feedback capture for the needs-review queue
5. Optional local or hosted LLM rewriting behind strict citation checks

## License

MIT — see `LICENSE`.
