"""Shared embedding, indexing, and similarity-search logic for Ask-Once."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
PERSIST_DIRECTORY = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "study_questions"
DUPLICATE_THRESHOLD = 0.55
RELATED_THRESHOLD = 0.30

QUESTION_COLUMNS = {"id", "category", "question", "answer"}
TEST_COLUMNS = {
    "id",
    "question",
    "scenario",
    "expected_question_id",
    "expected_label",
}
LABELS = ("Already asked", "Related", "Different")
Embedder = Any


def _read_csv(path: str | Path, required: set[str]) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    try:
        frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read CSV file {source}: {exc}") from exc
    if frame.empty:
        raise ValueError(f"CSV file contains no rows: {source}")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(sorted(missing))}")
    for column in required:
        frame[column] = frame[column].astype(str).str.strip()
        if (frame[column] == "").any() and column != "expected_question_id":
            raise ValueError(f"{source} contains an empty value in required column '{column}'")
    if frame["id"].duplicated().any():
        duplicates = frame.loc[frame["id"].duplicated(), "id"].tolist()
        raise ValueError(f"{source} contains duplicate IDs: {', '.join(duplicates)}")
    return frame


def load_question_bank(path: str | Path) -> pd.DataFrame:
    """Load and validate the question bank."""
    frame = _read_csv(path, QUESTION_COLUMNS)
    return frame


def load_test_questions(
    path: str | Path,
    bank: pd.DataFrame | None = None,
    bank_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load evaluation questions and verify labels and bank references."""
    frame = _read_csv(path, TEST_COLUMNS)
    if not set(frame["scenario"]).issubset({"paraphrase", "related", "unrelated"}):
        raise ValueError("Test scenarios must be paraphrase, related, or unrelated")
    if not set(frame["expected_label"]).issubset(LABELS):
        raise ValueError(f"Expected labels must be one of: {', '.join(LABELS)}")
    if bank is None:
        source = bank_path or Path(path).with_name("questions.csv")
        bank = load_question_bank(source)
    valid_ids = set(bank["id"])
    paraphrases = frame["scenario"] == "paraphrase"
    if (frame.loc[paraphrases, "expected_question_id"] == "").any():
        raise ValueError("Every paraphrase test must provide an expected_question_id")
    invalid_ids = set(frame.loc[paraphrases, "expected_question_id"]) - valid_ids
    if invalid_ids:
        raise ValueError(
            f"Test questions reference unknown bank IDs: {', '.join(sorted(invalid_ids))}"
        )
    expected_by_scenario = {
        "paraphrase": "Already asked",
        "related": "Related",
        "unrelated": "Different",
    }
    for scenario, label in expected_by_scenario.items():
        invalid = frame.loc[frame["scenario"] == scenario, "expected_label"] != label
        if invalid.any():
            raise ValueError(f"Scenario '{scenario}' must use expected label '{label}'")
    return frame


def load_embedding_model(model_name: str = MODEL_NAME) -> Embedder:
    """Load a sentence-transformers model on demand."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Install project dependencies "
            "with 'python -m pip install -r requirements.txt'."
        ) from exc
    return SentenceTransformer(model_name, device="cpu")


def _encode(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    if callable(embedder) and not hasattr(embedder, "encode"):
        vectors = embedder(texts)
    else:
        vectors = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    result = np.asarray(vectors, dtype=np.float32)
    if result.ndim != 2 or result.shape[0] != len(texts):
        raise ValueError("The embedding model returned an invalid vector array")
    if not np.isfinite(result).all():
        raise ValueError("The embedding model returned non-finite values")
    return result


def _document_text(row: dict[str, str]) -> str:
    return f"{row['question']} [SEP] {row['answer']}"


def get_collection(
    persist_directory: str | Path = PERSIST_DIRECTORY,
    model_name: str = MODEL_NAME,
    rebuild: bool = False,
) -> Any:
    """Open or create the persistent collection, resetting it when requested."""
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "ChromaDB is not installed. Install project dependencies with "
            "'python -m pip install -r requirements.txt'."
        ) from exc

    client = chromadb.PersistentClient(path=str(persist_directory))
    collection_names = {
        collection if isinstance(collection, str) else collection.name
        for collection in client.list_collections()
    }
    if rebuild and COLLECTION_NAME in collection_names:
        client.delete_collection(COLLECTION_NAME)
        collection_names.remove(COLLECTION_NAME)
    if COLLECTION_NAME in collection_names:
        collection = client.get_collection(COLLECTION_NAME)
        stored_model = (collection.metadata or {}).get("embedding_model")
        if stored_model != model_name:
            client.delete_collection(COLLECTION_NAME)
            collection_names.remove(COLLECTION_NAME)
        else:
            return collection
    return client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": model_name},
    )


def build_index(
    bank: pd.DataFrame,
    persist_directory: str | Path = PERSIST_DIRECTORY,
    model_name: str = MODEL_NAME,
    embedder: Embedder | None = None,
    rebuild: bool = False,
    batch_size: int = 128,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Upsert bank records and remove stale IDs from the persistent collection."""
    if bank.empty:
        raise ValueError("Cannot build an index from an empty question bank")
    model = embedder or load_embedding_model(model_name)
    collection = get_collection(persist_directory, model_name, rebuild=rebuild)
    records = bank.to_dict(orient="records")
    present_ids = {str(row["id"]) for row in records}

    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]
        embeddings = _encode(model, [_document_text(row) for row in batch])
        collection.upsert(
            ids=[str(row["id"]) for row in batch],
            documents=[str(row["question"]) for row in batch],
            metadatas=[
                {
                    "category": str(row["category"]),
                    "answer": str(row["answer"]),
                }
                for row in batch
            ],
            embeddings=embeddings.tolist(),
        )
        if progress:
            progress(min(offset + len(batch), len(records)), len(records))

    existing_ids = collection.get(include=[])["ids"]
    stale_ids = sorted(set(existing_ids) - present_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)
    return collection.count()


def label_similarity(
    similarity: float,
    duplicate_threshold: float = DUPLICATE_THRESHOLD,
    related_threshold: float = RELATED_THRESHOLD,
) -> str:
    if duplicate_threshold <= related_threshold:
        raise ValueError("duplicate_threshold must be greater than related_threshold")
    if similarity >= duplicate_threshold:
        return "Already asked"
    if similarity >= related_threshold:
        return "Related"
    return "Different"


def format_search_results(
    ids: Iterable[str],
    documents: Iterable[str],
    metadatas: Iterable[dict[str, Any]],
    distances: Iterable[float],
) -> list[dict[str, Any]]:
    """Convert Chroma query output into consistently sorted result records."""
    results = []
    for identifier, question, metadata, distance in zip(ids, documents, metadatas, distances):
        similarity = 1.0 - float(distance)
        results.append(
            {
                "id": str(identifier),
                "question": question,
                "answer": metadata["answer"],
                "category": metadata["category"],
                "similarity": similarity,
                "label": label_similarity(similarity),
            }
        )
    return sorted(results, key=lambda result: result["similarity"], reverse=True)


def filter_results_by_category(
    results: Iterable[dict[str, Any]], category: str | None
) -> list[dict[str, Any]]:
    if not category or category == "All categories":
        return list(results)
    return [result for result in results if result["category"] == category]


def query_questions(
    question: str,
    collection: Any,
    embedder: Embedder,
    top_k: int = 5,
    category: str | None = None,
) -> list[dict[str, Any]]:
    if not question.strip():
        raise ValueError("Enter a question before searching")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    count = collection.count()
    if count == 0:
        raise RuntimeError("The question index is empty. Build the index before searching.")
    query_vector = _encode(embedder, [question.strip()])[0].tolist()
    where = {"category": category} if category and category != "All categories" else None
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, count),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return format_search_results(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    )


def compare_sentences(first: str, second: str, embedder: Embedder) -> float:
    if not first.strip() or not second.strip():
        raise ValueError("Enter both sentences before comparing")
    vectors = _encode(embedder, [first.strip(), second.strip()])
    first_norm, second_norm = np.linalg.norm(vectors[0]), np.linalg.norm(vectors[1])
    if first_norm == 0 or second_norm == 0:
        raise ValueError("The embedding model returned a zero-length sentence vector")
    return float(np.dot(vectors[0], vectors[1]) / (first_norm * second_norm))


def find_duplicate_pairs(
    bank: pd.DataFrame,
    embedder: Embedder,
    threshold: float = DUPLICATE_THRESHOLD,
) -> list[dict[str, Any]]:
    if not 0 <= threshold <= 1:
        raise ValueError("Duplicate threshold must be between 0 and 1")
    records = bank.to_dict(orient="records")
    if len(records) < 2:
        return []
    vectors = _encode(embedder, [_document_text(row) for row in records])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("The embedding model returned a zero-length question vector")
    similarities = (vectors / norms) @ (vectors / norms).T
    pairs = []
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            score = float(similarities[left, right])
            if score >= threshold:
                pairs.append(
                    {
                        "id_1": str(records[left]["id"]),
                        "question_1": str(records[left]["question"]),
                        "id_2": str(records[right]["id"]),
                        "question_2": str(records[right]["question"]),
                        "similarity": score,
                    }
                )
    return sorted(pairs, key=lambda pair: pair["similarity"], reverse=True)


def project_embeddings(
    bank: pd.DataFrame,
    embedder: Embedder,
    query: str | None = None,
) -> list[dict[str, Any]]:
    if len(bank) < 2:
        raise ValueError("At least two bank questions are needed to create an embedding map")
    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is not installed. Install project dependencies with "
            "'python -m pip install -r requirements.txt'."
        ) from exc

    records = bank.to_dict(orient="records")
    texts = [_document_text(row) for row in records]
    if query and query.strip():
        vectors = _encode(embedder, [*texts, query.strip()])
    else:
        vectors = _encode(embedder, texts)
    coordinates = PCA(n_components=2).fit_transform(vectors)
    projected = [
        {
            "id": str(row["id"]),
            "question": str(row["question"]),
            "category": str(row["category"]),
            "x": float(coordinates[index, 0]),
            "y": float(coordinates[index, 1]),
            "is_query": False,
        }
        for index, row in enumerate(records)
    ]
    if query and query.strip():
        projected.append(
            {
                "id": "Your question",
                "question": query.strip(),
                "category": "Your question",
                "x": float(coordinates[-1, 0]),
                "y": float(coordinates[-1, 1]),
                "is_query": True,
            }
        )
    return projected
