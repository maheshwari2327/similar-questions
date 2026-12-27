"""Build or update the local ChromaDB question index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from similarity_engine import MODEL_NAME, PERSIST_DIRECTORY, build_index, load_question_bank

DATA_PATH = Path(__file__).resolve().parent / "data" / "questions.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Ask-Once semantic search index.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Discard the existing collection and embed every question again.",
    )
    args = parser.parse_args(argv)
    try:
        bank = load_question_bank(DATA_PATH)
        print(f"Preparing to index {len(bank)} questions with {MODEL_NAME}.")
        count = build_index(
            bank,
            persist_directory=PERSIST_DIRECTORY,
            rebuild=args.rebuild,
            progress=lambda done, total: print(f"Indexed {done}/{total} questions."),
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Index build failed: {exc}", file=sys.stderr)
        return 1
    print(f"Index ready: {count} questions stored in {PERSIST_DIRECTORY}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
