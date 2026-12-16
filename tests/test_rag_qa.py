import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import evaluate_retrieval  # noqa: E402
from rag_qa import (  # noqa: E402
    Chunk, TfidfIndex, answer, answer_sentences, chunk_text,
    load_documents, main, split_sentences, tokenize,
)


class TestTokenizeAndChunk(unittest.TestCase):
    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is React?"), ["react"])

    def test_tokenize_keeps_numbers_and_lowercases(self):
        self.assertEqual(tokenize("YOLOv8 in 2026"), ["yolov8", "2026"])

    def test_tokenize_empty_and_punctuation(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("?!..."), [])

    def test_chunking_overlap(self):
        chunks = chunk_text(" ".join(str(i) for i in range(250)), max_words=100, overlap_words=10)
        self.assertGreaterEqual(len(chunks), 3)
        # Overlap: last words of chunk 1 reappear at the start of chunk 2.
        self.assertTrue(set(chunks[0].split()[-10:]) <= set(chunks[1].split()))

    def test_chunking_short_and_empty(self):
        self.assertEqual(chunk_text("hello world"), ["hello world"])
        self.assertEqual(chunk_text("   "), [])

    def test_chunking_invalid_params(self):
        with self.assertRaises(ValueError):
            chunk_text("a b c", max_words=0)
        with self.assertRaises(ValueError):
            chunk_text("a b c", max_words=10, overlap_words=10)
        with self.assertRaises(ValueError):
            chunk_text("a b c", max_words=10, overlap_words=-1)

    def test_split_sentences(self):
        self.assertEqual(
            split_sentences("One. Two? Three!"),
            ["One.", "Two?", "Three!"],
        )
        self.assertEqual(split_sentences(""), [])


class TestIndex(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex([
            Chunk("web.txt", 0, "React builds component based user interfaces with TypeScript."),
            Chunk("cv.txt", 0, "YOLO object detection predicts bounding boxes in images."),
            Chunk("db.txt", 0, "PostgreSQL is a relational database with SQL queries."),
        ])

    def test_search_ranks_relevant_chunk_first(self):
        results = self.index.search("bounding boxes detection")
        self.assertTrue(results)
        self.assertEqual(results[0][0].source, "cv.txt")
        self.assertGreater(results[0][1], 0)

    def test_search_no_match_and_stopword_only_query(self):
        self.assertEqual(self.index.search("quantum chromodynamics"), [])
        self.assertEqual(self.index.search("what is the"), [])

    def test_search_top_k_limits_and_validates(self):
        self.assertLessEqual(len(self.index.search("React TypeScript interfaces", top_k=1)), 1)
        with self.assertRaises(ValueError):
            self.index.search("React", top_k=0)

    def test_search_deterministic_ties(self):
        index = TfidfIndex([
            Chunk("b.txt", 0, "identical content here"),
            Chunk("a.txt", 0, "identical content here"),
        ])
        self.assertEqual([c.source for c, _ in index.search("identical")], ["a.txt", "b.txt"])

    def test_empty_index(self):
        index = TfidfIndex([])
        self.assertEqual(len(index), 0)
        self.assertEqual(index.search("anything"), [])

    def test_answer_cites_source(self):
        out = answer(self.index, "What does React build?")
        self.assertIn("React", out)
        self.assertIn("[web.txt]", out)

    def test_answer_no_match_message(self):
        self.assertIn("No relevant passage", answer(self.index, "quantum chromodynamics"))

    def test_answer_sentences_structured_and_deduped(self):
        rows = answer_sentences(self.index, "React interfaces TypeScript", max_sentences=2)
        self.assertLessEqual(len(rows), 2)
        self.assertEqual(len({r["sentence"] for r in rows}), len(rows))
        self.assertIn("score", rows[0])
        with self.assertRaises(ValueError):
            answer_sentences(self.index, "React", max_sentences=0)


class TestLoadDocuments(unittest.TestCase):
    def test_load_directory_dedupes_and_filters_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("Alpha beta gamma.", encoding="utf-8")
            (root / "b.md").write_text("Delta epsilon zeta.", encoding="utf-8")
            (root / "c.pdf").write_text("ignored", encoding="utf-8")
            chunks = load_documents([root, root / "a.txt"])  # a.txt twice -> once
            self.assertEqual(sorted(Path(c.source).name for c in chunks), ["a.txt", "b.md"])

    def test_load_missing_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_documents([Path("/nonexistent/definitely-missing.txt")])

    def test_load_empty_file_yields_no_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.txt"
            empty.write_text("", encoding="utf-8")
            self.assertEqual(load_documents([empty]), [])


class TestEvaluateRetrieval(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex([
            Chunk("web.txt", 0, "React builds user interfaces."),
            Chunk("cv.txt", 0, "YOLO predicts bounding boxes."),
        ])

    def test_hit_metrics_perfect(self):
        result = evaluate_retrieval(self.index, [
            {"question": "React interfaces", "expected_source": "web.txt"},
            {"question": "YOLO bounding boxes", "expected_source": "cv.txt"},
        ])
        self.assertEqual(result["hit_at_1"], 1.0)
        self.assertEqual(result["mrr"], 1.0)

    def test_miss_counts_against_metrics(self):
        result = evaluate_retrieval(self.index, [
            {"question": "React interfaces", "expected_source": "web.txt"},
            {"question": "quantum chromodynamics", "expected_source": "cv.txt"},
        ])
        self.assertEqual(result["hit_at_1"], 0.5)
        self.assertIsNone(result["per_query"][1]["rank"])

    def test_invalid_queries_raise(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval(self.index, [])
        with self.assertRaises(ValueError):
            evaluate_retrieval(self.index, [{"question": "x"}])


class TestCli(unittest.TestCase):
    def test_cli_json_output(self):
        docs = Path(__file__).resolve().parents[1] / "sample_docs"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([str(docs), "-q", "How is detection quality measured?", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["answers"])
        self.assertIn("precision", payload["answers"][0]["sentence"])

    def test_cli_missing_docs_returns_1(self):
        self.assertEqual(main(["/nonexistent/missing-dir", "-q", "x"]), 1)


if __name__ == "__main__":
    unittest.main()
