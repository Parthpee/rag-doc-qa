# RAG Document Q&A CLI (TF-IDF, no API keys)

A small, runnable retrieval-augmented Q&A tool in pure Python (standard library
only). It indexes your `.txt` / `.md` documents with a TF-IDF index implemented
from scratch and answers questions **extractively** — returning the most
relevant sentences with source citations. No LLM, no external API, no keys.

## Why this exists

Production RAG stacks hide retrieval behind embeddings and vector databases.
This project builds the classic lexical baseline by hand — tokenisation,
chunking, IDF weighting, cosine similarity — so every ranking decision is
inspectable, and includes a labelled evaluation script so retrieval quality is
measured rather than asserted.

## Architecture

```
documents (.txt/.md, files or directories)
        │
        ▼
load_documents()   dedupe files, fail loudly on missing paths
        │
        ▼
chunk_text()       word windows (default 120 words, 20-word overlap)
        │
        ▼
TfidfIndex         tokenise → document frequencies → smoothed IDF
                   → L2-normalised sparse TF-IDF vectors
        │
        ▼
search(query)      cosine similarity, deterministic tie-breaking
        │
        ▼
answer_sentences() sentence re-ranking by chunk score + query overlap,
                   de-duplicated, each with source citation + score
```

- `rag_qa.py` — the whole pipeline + CLI (interactive, one-shot, `--json`).
- `evaluate.py` — retrieval evaluation (hit@1, hit@k, MRR) on labelled queries.
- `eval_queries.json` — 8 hand-labelled queries against the sample docs.
- `sample_docs/` — two tiny documents (computer vision, web engineering).
- `tests/test_rag_qa.py` — 23 unit tests, stdlib `unittest`, no dependencies.

## Usage

```bash
# One-shot question
python3 rag_qa.py sample_docs -q "How is detection quality measured?"

# Interactive mode (empty line or 'quit' to exit)
python3 rag_qa.py sample_docs

# Machine-readable output for scripting
python3 rag_qa.py sample_docs -q "What is React used for?" --json

# Tune retrieval / chunking
python3 rag_qa.py docs/ notes.md -q "..." --top-k 5 --max-sentences 5 \
    --chunk-words 200 --overlap-words 40

# Evaluate retrieval on labelled queries
python3 evaluate.py sample_docs
python3 evaluate.py sample_docs --top-k 5 --json
```

Requires Python 3.10+. Nothing to install.

## Sample output

Actual output on the bundled sample docs:

```
$ python3 rag_qa.py sample_docs -q "How is detection quality measured?"
Indexed 2 chunk(s) from 2 file(s).
- Detection quality is commonly measured with precision, recall, and mean average precision. [computer_vision.txt]
- Object detection models such as YOLO predict bounding boxes and class labels for objects in an image. [computer_vision.txt]
- A confidence threshold controls the trade-off between precision and recall: a higher threshold usually increases precision but lowers recall. [computer_vision.txt]

$ python3 evaluate.py sample_docs
Queries: 8  (sample docs only — sanity check, not a benchmark)
hit@1: 1.000   hit@3: 1.000   MRR: 1.000
```

The perfect evaluation score reflects 8 easy queries over 2 tiny documents —
it sanity-checks the pipeline, it is **not** a benchmark result. Point
`evaluate.py --queries` at your own labelled set for meaningful numbers.

## Design decisions

- **Extractive, not generative.** Answers are quoted sentences with citations,
  so the tool can never hallucinate text that is not in your documents. The
  trade-off: it cannot synthesise or rephrase.
- **TF-IDF from scratch, stdlib only.** Zero install friction and every weight
  is explainable. Smoothed IDF (`log((1+n)/(1+df)) + 1`, sklearn-style) keeps
  weights positive and defined for all terms.
- **Overlapping chunks.** A 20-word overlap stops answers that straddle a
  chunk boundary from being split across two weak matches.
- **Deterministic ranking.** Score ties break by source, then chunk index —
  same input, same output, on every run and platform.
- **Fail loudly.** Missing paths, invalid chunking parameters and empty
  corpora produce clear errors and exit code 1 instead of silent empty answers.
- **Duplicate inputs load once**, so passing a directory and a file inside it
  does not double-count term frequencies.

## Limitations (honest scope)

- Lexical matching only: paraphrases sharing no keywords with the source are
  missed. Semantic/embedding retrieval would be the next step.
- Tokeniser is ASCII alphanumeric — non-ASCII letters (e.g. German umlauts)
  are dropped, and there is no stemming ("detect" ≠ "detection").
- Sentence splitting is a simple punctuation heuristic; abbreviations such as
  "e.g." can split early.
- The whole index lives in memory and is rebuilt per run; fine for small
  corpora, not for millions of documents.
- Not a production RAG system: no persistence, no access control, no LLM.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

23 tests covering tokenisation, chunking edge cases and invalid parameters,
ranking, deterministic ties, empty index, structured answers, document
loading (dedupe, extension filtering, missing paths), evaluation metrics
(hit@k/MRR including misses), and the CLI (`--json`, error exit codes).
CI (`.github/workflows/ci.yml`) runs them on Python 3.10–3.12 plus CLI and
evaluation smoke tests.

## Roadmap

- [ ] Optional embedding retriever behind the same `search()` interface, with
      a head-to-head evaluation against this TF-IDF baseline.
- [ ] BM25 scoring as an alternative ranker, compared on labelled queries.
- [ ] Unicode-aware tokenisation and optional stemming.
- [ ] Index persistence (save/load) for larger corpora.
- [ ] PDF/HTML loaders.

## License

MIT — see [LICENSE](LICENSE). Contributions welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md).
