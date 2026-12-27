"""Search the Ask-Once question bank from the command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from similarity_engine import (
    MODEL_NAME,
    PERSIST_DIRECTORY,
    get_collection,
    load_embedding_model,
    load_question_bank,
    query_questions,
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "questions.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find semantically similar study questions.")
    parser.add_argument("question", nargs="+", help="Question to search for")
    parser.add_argument("--top-k", type=int, default=5, help="Number of matches to show (default: 5)")
    parser.add_argument("--category", help="Restrict results to a category")
    args = parser.parse_args(argv)
    question = " ".join(args.question)

    try:
        bank = load_question_bank(DATA_PATH)
        categories = set(bank["category"])
        if args.category and args.category not in categories:
            raise ValueError(f"Unknown category '{args.category}'. Choose from: {', '.join(sorted(categories))}")
        collection = get_collection(PERSIST_DIRECTORY, MODEL_NAME)
        model = load_embedding_model(MODEL_NAME)
        results = query_questions(question, collection, model, args.top_k, args.category)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Search failed: {exc}", file=sys.stderr)
        if "index is empty" in str(exc):
            print("Build it first with: python build_index.py", file=sys.stderr)
        return 1

    for rank, result in enumerate(results, start=1):
        print(
            f"\n{rank}. {result['label']} - {result['similarity']:.3f} "
            f"({result['category']}, {result['id']})\n"
            f"   {result['question']}\n"
            f"   Answer: {result['answer']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
