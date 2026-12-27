"""A small teaching demo for sentence embeddings and cosine similarity."""

from __future__ import annotations

from similarity_engine import MODEL_NAME, compare_sentences, load_embedding_model


def main() -> None:
    first = "A model memorizes examples and fails on new data."
    second = "The system overfits its training set and generalizes poorly."
    print("An embedding is a vector of numbers representing information about a text.")
    print(f"This demo uses {MODEL_NAME}; the first run downloads the model.")
    model = load_embedding_model()
    vectors = model.encode([first, second], convert_to_numpy=True, show_progress_bar=False)
    print(f"\nSentence 1: {first}\nVector shape: {vectors[0].shape}")
    print(f"\nSentence 2: {second}\nVector shape: {vectors[1].shape}")
    score = compare_sentences(first, second, model)
    print(f"\nCosine similarity: {score:.3f}")
    print("Cosine similarity compares vector direction: larger values usually mean closer meaning.")
    print("A similarity score is a clue, not proof that two questions have identical intent.")


if __name__ == "__main__":
    main()
