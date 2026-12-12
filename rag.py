"""Local-first extractive RAG over fictional operations SOPs.

Retrieval is TF-IDF + cosine similarity, implemented with the standard
library only. There is no LLM, no embeddings model, and no external API
call in the default path. Answers are sentences copied from retrieved
chunks, each followed by a citation marker like [sla-escalation#2].
When retrieval confidence is low the assistant refuses and flags the
question for human review instead of guessing.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "should",
    "the", "to", "what", "when", "where", "who", "why", "with", "we", "you",
    "our", "your", "if", "then", "than", "this", "that", "there", "their",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
# Confidence below this cosine score -> needs human review, no answer.
MIN_CONFIDENCE = 0.20


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Chunk:
    doc: str          # source document slug, e.g. "sla-escalation"
    chunk_id: str     # e.g. "sla-escalation#2"
    heading: str
    text: str
    tokens: list[str] = field(default_factory=list)


def chunk_document(doc: str, markdown: str) -> list[Chunk]:
    """Split a markdown doc into chunks by heading, then by paragraph."""
    chunks: list[Chunk] = []
    heading = doc
    buffer: list[str] = []

    def flush():
        text = " ".join(buffer).strip()
        buffer.clear()
        if len(text) < 40:
            return
        cid = f"{doc}#{len(chunks) + 1}"
        chunks.append(Chunk(doc=doc, chunk_id=cid, heading=heading,
                            text=text, tokens=tokenize(heading + " " + text)))

    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith("#"):
            flush()
            heading = line.lstrip("#").strip() or doc
        elif not line:
            flush()
        elif line.startswith(("- ", "* ")):
            buffer.append(line[2:].strip())
            flush()
        else:
            buffer.append(line)
    flush()
    return chunks


class TfidfIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        n = len(chunks) or 1
        df: Counter = Counter()
        for c in chunks:
            df.update(set(c.tokens))
        self.idf = {t: math.log((n + 1) / (count + 1)) + 1.0 for t, count in df.items()}
        self.vectors = [self._vector(c.tokens) for c in chunks]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        qvec = self._vector(tokenize(query))
        if not qvec:
            return []
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(qvec[t] * vec.get(t, 0.0) for t in qvec)
            if score > 0:
                scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def load_corpus(corpus_dir: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for name in sorted(os.listdir(corpus_dir)):
        if name.endswith(".md"):
            with open(os.path.join(corpus_dir, name), encoding="utf-8") as fh:
                chunks.extend(chunk_document(name[:-3], fh.read()))
    return chunks


def _best_sentences(chunk: Chunk, query_tokens: set[str], limit: int = 2) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if len(s.strip()) > 20]
    if not sentences:
        return [chunk.text]
    ranked = sorted(sentences,
                    key=lambda s: len(query_tokens & set(tokenize(s))), reverse=True)
    chosen = [s for s in ranked[:limit] if query_tokens & set(tokenize(s))]
    return chosen or ranked[:1]


class OpsAssistant:
    """Extractive QA. Optional LLM rewriting is a disabled stub, see below."""

    def __init__(self, corpus_dir: str | None = None, min_confidence: float = MIN_CONFIDENCE):
        base = os.path.dirname(os.path.abspath(__file__))
        self.corpus_dir = corpus_dir or os.path.join(base, "corpus")
        self.chunks = load_corpus(self.corpus_dir)
        self.index = TfidfIndex(self.chunks)
        self.min_confidence = min_confidence

    def retrieve(self, question: str, k: int = 3):
        return self.index.search(question, k=k)

    def answer(self, question) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"status": "invalid", "answer": None, "citations": [],
                    "confidence": 0.0,
                    "message": "Question must be a non-empty string."}
        question = question.strip()
        if len(question) > 2000:
            return {"status": "invalid", "answer": None, "citations": [],
                    "confidence": 0.0, "message": "Question is too long (max 2000 characters)."}
        hits = self.retrieve(question, k=3)
        if not hits or hits[0][1] < self.min_confidence:
            return {"status": "needs_review", "answer": None,
                    "confidence": hits[0][1] if hits else 0.0,
                    "citations": [self._citation(c, s) for c, s in hits],
                    "message": ("Retrieval confidence is too low to answer safely. "
                                "A human should review this question; no answer was generated.")}
        qtokens = set(tokenize(question))
        parts, citations = [], []
        for chunk, score in hits[:2]:
            if score < self.min_confidence:
                continue
            for sentence in _best_sentences(chunk, qtokens):
                parts.append(f"{sentence} [{chunk.chunk_id}]")
            citations.append(self._citation(chunk, score))
        return {"status": "answered", "answer": " ".join(parts),
                "confidence": hits[0][1], "citations": citations,
                "message": "Extractive answer from fictional SOPs. Human approval required before acting on it."}

    @staticmethod
    def _citation(chunk: Chunk, score: float) -> dict:
        return {"doc": chunk.doc, "chunk_id": chunk.chunk_id,
                "heading": chunk.heading, "score": score,
                "snippet": chunk.text[:240]}


class OptionalLLMRewriter:
    """Stub only. Disabled by default; no API key is read and no network
    call is made. A future version could rewrite extractive answers, but
    citations and human approval would still be required."""

    enabled = False

    def rewrite(self, answer: str) -> str:
        raise NotImplementedError("LLM rewriting is disabled in this local MVP.")
