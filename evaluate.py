"""Evaluate semantic search and optionally compare embedding models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from similarity_engine import (
    MODEL_NAME,
    PERSIST_DIRECTORY,
    build_index,
    get_collection,
    load_embedding_model,
    load_question_bank,
    load_test_questions,
    query_questions,
)

ROOT = Path(__file__).resolve().parent
BANK_PATH = ROOT / "data" / "questions.csv"
TEST_PATH = ROOT / "data" / "test_questions.csv"
COMPARISON_MODELS = {
    "BAAI/bge-small-en-v1.5": "bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5": "bge-base-en-v1.5",
    "thenlper/gte-base": "gte-base",
    "sentence-transformers/multi-qa-mpnet-base-dot-v1": "multi-qa-mpnet-base-dot-v1",
    MODEL_NAME: "all-mpnet-base-v2",
}


def evaluate_index() -> int:
    bank = load_question_bank(BANK_PATH)
    tests = load_test_questions(TEST_PATH, bank=bank)
    collection = get_collection(PERSIST_DIRECTORY, MODEL_NAME)
    if collection.count() == 0:
        print("The index is missing or empty; building it before evaluation.")
        build_index(bank, PERSIST_DIRECTORY)
        collection = get_collection(PERSIST_DIRECTORY, MODEL_NAME)
    model = load_embedding_model(MODEL_NAME)

    paraphrases = tests[tests["scenario"] == "paraphrase"]
    related = tests[tests["scenario"] == "related"]
    unrelated = tests[tests["scenario"] == "unrelated"]
    top1 = top3 = 0
    related_correct = 0
    unrelated_different = 0

    print("Per-question results:")
    for row in tests.to_dict(orient="records"):
        results = query_questions(row["question"], collection, model, top_k=3)
        first = results[0]
        expected_id = row["expected_question_id"] or "(none)"
        predicted_id = first["id"]
        if row["scenario"] == "paraphrase":
            top1 += predicted_id == row["expected_question_id"]
            top3 += any(item["id"] == row["expected_question_id"] for item in results)
        elif row["scenario"] == "related":
            related_correct += first["label"] == row["expected_label"]
        else:
            unrelated_different += first["label"] == "Different"
        print(
            f"{row['id']} [{row['scenario']}]: expected {expected_id} / "
            f"{row['expected_label']}; predicted {predicted_id} / {first['label']} "
            f"({first['similarity']:.3f})"
        )

    print("\nMeasured evaluation:")
    print(f"Paraphrase top-1: {top1}/{len(paraphrases)} ({top1 / len(paraphrases):.1%})")
    print(f"Paraphrase top-3: {top3}/{len(paraphrases)} ({top3 / len(paraphrases):.1%})")
    print(
        f"Related-question label accuracy: {related_correct}/{len(related)} "
        f"({related_correct / len(related):.1%})"
    )
    print(f"Unrelated questions labeled Different: {unrelated_different}/{len(unrelated)}")
    return 0


def compare_models() -> int:
    bank = load_question_bank(BANK_PATH).to_dict(orient="records")
    tests = load_test_questions(TEST_PATH, bank=load_question_bank(BANK_PATH))
    print("Model comparison can download several large models on first use.")
    for model_name, short_name in COMPARISON_MODELS.items():
        model = load_embedding_model(model_name)
        for include_answers in (False, True):
            document_texts = [
                f"{row['question']} [SEP] {row['answer']}" if include_answers else row["question"]
                for row in bank
            ]
            documents = model.encode(
                document_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True
            )
            queries = model.encode(
                tests["question"].tolist(),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            scores = queries @ documents.T
            paraphrase_rows = np.flatnonzero(tests["scenario"].to_numpy() == "paraphrase")
            id_to_index = {row["id"]: index for index, row in enumerate(bank)}
            top1 = top3 = 0
            for index in paraphrase_rows:
                expected = id_to_index[tests.iloc[index]["expected_question_id"]]
                order = np.argsort(scores[index])[::-1]
                top1 += order[0] == expected
                top3 += expected in order[:3]
            text_mode = "question + answer" if include_answers else "question only"
            print(
                f"{short_name:30} | {text_mode:16} | "
                f"top-1 {top1}/{len(paraphrase_rows)} | top-3 {top3}/{len(paraphrase_rows)}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure Ask-Once search quality on test questions.")
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Compare five free models using question-only and question-plus-answer embeddings.",
    )
    args = parser.parse_args(argv)
    try:
        return compare_models() if args.compare_models else evaluate_index()
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
