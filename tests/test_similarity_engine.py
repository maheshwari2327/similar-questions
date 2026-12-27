from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from similarity_engine import (
    filter_results_by_category,
    find_duplicate_pairs,
    format_search_results,
    label_similarity,
    load_question_bank,
    load_test_questions,
    query_questions,
)

ROOT = Path(__file__).resolve().parents[1]


class EmptyCollection:
    def count(self) -> int:
        return 0


class DeterministicEmbedder:
    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            if text.startswith("first"):
                vectors.append([1.0, 0.0, 0.0])
            elif text.startswith("second"):
                vectors.append([0.0, 1.0, 0.0])
            elif text.startswith("third"):
                vectors.append([0.0, 0.0, 1.0])
            else:
                vectors.append([1.0, 1.0, 0.0])
        return np.asarray(vectors, dtype=np.float32)


class SimilarityEngineTests(unittest.TestCase):
    def test_similarity_label_boundaries(self):
        self.assertEqual(label_similarity(0.55), "Already asked")
        self.assertEqual(label_similarity(0.5499), "Related")
        self.assertEqual(label_similarity(0.30), "Related")
        self.assertEqual(label_similarity(0.2999), "Different")
        with self.assertRaises(ValueError):
            label_similarity(0.5, duplicate_threshold=0.3, related_threshold=0.4)

    def test_formatting_converts_distance_and_sorts_descending(self):
        results = format_search_results(
            ["lower", "higher"],
            ["Lower match", "Higher match"],
            [
                {"category": "Python", "answer": "Answer one"},
                {"category": "AI", "answer": "Answer two"},
            ],
            [0.6, 0.2],
        )
        self.assertEqual([item["id"] for item in results], ["higher", "lower"])
        self.assertAlmostEqual(results[0]["similarity"], 0.8)
        self.assertEqual(results[0]["answer"], "Answer two")
        self.assertEqual(results[0]["label"], "Already asked")

    def test_category_filter_returns_only_requested_category(self):
        results = [
            {"category": "Python", "id": "p1"},
            {"category": "AI", "id": "a1"},
        ]
        self.assertEqual(
            filter_results_by_category(results, "AI"),
            [{"category": "AI", "id": "a1"}],
        )
        self.assertEqual(filter_results_by_category(results, None), results)

    def test_question_bank_and_test_set_are_valid(self):
        bank = load_question_bank(ROOT / "data" / "questions.csv")
        tests = load_test_questions(ROOT / "data" / "test_questions.csv", bank=bank)
        self.assertEqual(len(bank), 88)
        self.assertEqual(len(tests), 30)
        self.assertEqual(tests["scenario"].value_counts().to_dict(), {
            "paraphrase": 18,
            "related": 6,
            "unrelated": 6,
        })

    def test_test_question_rejects_unknown_bank_id(self):
        bank = pd.DataFrame(
            [{"id": "q1", "category": "Python", "question": "Question?", "answer": "Answer."}]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tests.csv"
            path.write_text(
                "id,question,scenario,expected_question_id,expected_label\n"
                "t1,Reworded?,paraphrase,missing,Already asked\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown bank IDs"):
                load_test_questions(path, bank=bank)

    def test_question_bank_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.csv"
            path.write_text("id,question\nq1,What?\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_question_bank(path)

    def test_duplicate_pairs_include_each_unique_pair_once(self):
        bank = pd.DataFrame(
            [
                {"id": "q1", "category": "AI", "question": "first question", "answer": "one"},
                {"id": "q2", "category": "AI", "question": "first related", "answer": "two"},
                {"id": "q3", "category": "AI", "question": "second question", "answer": "three"},
            ]
        )
        pairs = find_duplicate_pairs(bank, DeterministicEmbedder(), threshold=0.99)
        self.assertEqual(len(pairs), 1)
        self.assertEqual({pairs[0]["id_1"], pairs[0]["id_2"]}, {"q1", "q2"})

    def test_query_reports_an_empty_index(self):
        with self.assertRaisesRegex(RuntimeError, "index is empty"):
            query_questions("Any question?", EmptyCollection(), DeterministicEmbedder())

    def test_ask_cli_without_question_prints_usage(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "ask.py")],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr.lower())

    def test_chroma_build_updates_records_and_removes_stale_ids(self):
        script = textwrap.dedent(
            """
            import sys
            import numpy as np
            import pandas as pd
            from similarity_engine import build_index, get_collection, query_questions

            class Embedder:
                def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
                    return np.asarray([
                        [1.0, 0.0, 0.0] if text.startswith("first") else [0.0, 1.0, 0.0]
                        for text in texts
                    ], dtype=np.float32)

            bank = pd.DataFrame([
                {"id": "q1", "category": "AI", "question": "first question", "answer": "one"},
                {"id": "q2", "category": "Python", "question": "second question", "answer": "two"},
            ])
            build_index(bank, sys.argv[1], embedder=Embedder())
            count = build_index(bank.iloc[[0]].copy(), sys.argv[1], embedder=Embedder())
            collection = get_collection(sys.argv[1])
            assert count == 1
            assert collection.get(include=[])["ids"] == ["q1"]
            results = query_questions("first question", collection, Embedder(), category="AI")
            assert [result["id"] for result in results] == ["q1"]
            """
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", script, directory],
                capture_output=True,
                text=True,
                cwd=ROOT,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
