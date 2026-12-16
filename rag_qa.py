#!/usr/bin/env python3
"""Extractive RAG document Q&A CLI.

Retrieval: TF-IDF (implemented from scratch, stdlib only) over text chunks.
Answering: extractive — returns the most relevant sentences with citations.
No external API keys, no LLM calls. This is a retrieval baseline, not a
generative system; it cannot synthesise answers beyond the source text.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens minus stopwords.

    Non-ASCII letters are dropped by the token pattern — a documented
    limitation of this baseline (see README).
    """
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_words: int = 120, overlap_words: int = 20) -> list[str]:
    """Word windows; consecutive chunks share `overlap_words` words."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap < max_words")
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []
    chunks, step = [], max_words - overlap_words
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + max_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str


class TfidfIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        n = len(chunks)
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self.vectors = [self._vectorize(tokens) for tokens in self.doc_tokens]

    def __len__(self) -> int:
        return len(self.chunks)

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {t: (c / len(tokens)) * self.idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """Up to `top_k` (chunk, cosine score), best first; ties break
        deterministically by source then chunk index for reproducibility."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        qvec = self._vectorize(tokenize(query))
        if not qvec:
            return []
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(qvec.get(t, 0.0) * v for t, v in vec.items())
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: (-item[1], item[0].source, item[0].index))
        return scored[:top_k]


SUPPORTED_SUFFIXES = {".txt", ".md"}


def load_documents(paths: list[Path], max_words: int = 120,
                   overlap_words: int = 20) -> list[Chunk]:
    """Load .txt/.md files (directories recursively) into chunks.

    Duplicate files load once; missing paths raise FileNotFoundError
    instead of being silently skipped.
    """
    chunks: list[Chunk] = []
    seen: set[Path] = set()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"no such file or directory: {path}")
        if path.is_dir():
            files = sorted(p for p in path.rglob("*")
                           if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
        else:
            files = [path]
        for file in files:
            resolved = file.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            text = file.read_text(encoding="utf-8", errors="replace")
            for i, piece in enumerate(chunk_text(text, max_words, overlap_words)):
                chunks.append(Chunk(source=str(file), index=i, text=piece))
    return chunks


def answer_sentences(index: TfidfIndex, question: str, top_k: int = 3,
                     max_sentences: int = 3) -> list[dict]:
    """Structured extractive answer: ranked sentences with source + score."""
    if max_sentences <= 0:
        raise ValueError("max_sentences must be positive")
    results = index.search(question, top_k=top_k)
    q_tokens = set(tokenize(question))
    candidates: list[tuple[float, str, str]] = []
    for chunk, score in results:
        for sentence in split_sentences(chunk.text):
            overlap = len(q_tokens & set(tokenize(sentence)))
            candidates.append((score + 0.05 * overlap, sentence, chunk.source))
    candidates.sort(key=lambda item: (-item[0], item[2], item[1]))
    seen: set[str] = set()
    out: list[dict] = []
    for score, sentence, source in candidates:
        if sentence in seen:
            continue
        seen.add(sentence)
        out.append({"sentence": sentence, "source": source, "score": round(score, 4)})
        if len(out) >= max_sentences:
            break
    return out


def answer(index: TfidfIndex, question: str, top_k: int = 3, max_sentences: int = 3) -> str:
    rows = answer_sentences(index, question, top_k=top_k, max_sentences=max_sentences)
    if not rows:
        return "No relevant passage found in the provided documents."
    return "\n".join(f"- {r['sentence']} [{Path(r['source']).name}]" for r in rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extractive TF-IDF document Q&A (no API keys, no LLM).",
        epilog="Example: python3 rag_qa.py sample_docs -q 'How is detection quality measured?'",
    )
    parser.add_argument("docs", nargs="+", type=Path, help="Text/markdown files or directories")
    parser.add_argument("-q", "--question", help="Question to ask; omit for interactive mode")
    parser.add_argument("--top-k", type=int, default=3, help="Chunks to retrieve (default 3)")
    parser.add_argument("--max-sentences", type=int, default=3, help="Sentences per answer (default 3)")
    parser.add_argument("--chunk-words", type=int, default=120, help="Words per chunk (default 120)")
    parser.add_argument("--overlap-words", type=int, default=20, help="Chunk overlap in words (default 20)")
    parser.add_argument("--json", action="store_true", help="Emit the answer as JSON")
    parser.add_argument("--quiet", action="store_true", help="Suppress the indexing banner")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        chunks = load_documents(args.docs, args.chunk_words, args.overlap_words)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not chunks:
        print("No documents loaded (no .txt/.md content found).", file=sys.stderr)
        return 1
    index = TfidfIndex(chunks)
    if not args.quiet and not args.json:
        print(f"Indexed {len(chunks)} chunk(s) from {len({c.source for c in chunks})} file(s).")

    def emit(question: str) -> None:
        if args.json:
            rows = answer_sentences(index, question, args.top_k, args.max_sentences)
            print(json.dumps({"question": question, "answers": rows}, indent=2))
        else:
            print(answer(index, question, top_k=args.top_k, max_sentences=args.max_sentences))

    try:
        if args.question:
            emit(args.question)
            return 0
        print("Ask a question (empty line or 'quit' to exit):")
        while True:
            try:
                question = input("> ").strip()
            except EOFError:
                break
            if not question or question.lower() in {"quit", "exit"}:
                break
            emit(question)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
