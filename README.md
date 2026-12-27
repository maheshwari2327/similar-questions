# Ask-Once: Similar Question Finder

Ask-Once helps students find questions that have already been asked, even when the wording differs. It embeds each bank question together with its answer, stores the vectors in a local ChromaDB collection, and searches by cosine similarity. Results include the closest questions, their answers, scores, and an easy-to-review label.

This is a teaching and discovery aid, not an automatic duplicate detector. Embeddings capture topic and semantic closeness, not guaranteed intent. For example, opposite concepts can still be related in vector space. Review the question and answer before deciding whether two questions are duplicates.

## Features

- Streamlit app with question search, category filtering, keyword-vs-semantic comparison, sentence comparison, a PCA embedding map, duplicate-pair search, and a how-it-works guide.
- Terminal search (`ask.py`) and local index creation (`build_index.py`).
- Evaluation against 30 separately worded examples and optional comparison of five free embedding models.
- Local persistent ChromaDB storage; no API key or paid service is required.
- 88 original study questions and answers across six categories.

## Project structure

```text
data/
    questions.csv          # id, category, question, answer
    test_questions.csv     # id, question, scenario, expected_question_id, expected_label
docs/                      # optional project images
tests/
    test_similarity_engine.py
similarity_engine.py       # validation, embeddings, index and similarity operations
build_index.py             # create or update the local vector index
ask.py                     # command-line semantic search
app.py                     # Streamlit application
evaluate.py                # evaluation and optional model comparison
learn_embeddings_step_by_step.py
requirements.txt
```

## Requirements and Windows setup

Use Python 3.10 or newer. Python 3.12 is a good choice. The first installation can take several minutes; `sentence-transformers` installs PyTorch and related packages. The default `all-mpnet-base-v2` model downloads the first time it is used (roughly 420 MB, depending on the current model files). Model files are cached by Hugging Face for later runs. No API keys are needed.

Open PowerShell in this project folder:

```powershell
# Create and activate an isolated environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, allow local scripts for your user:
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# Install the application and UI dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Build the persistent vector index:

```powershell
python build_index.py
```

Start the terminal search or the web app:

```powershell
python ask.py "Why does my model perform poorly on new data?"
python ask.py "How are tuples different from lists?" --top-k 5 --category Python
streamlit run app.py
```

The app checks for a local index at startup and builds one if it is missing or empty. The first build loads the model and can take a few minutes. The index is stored in `chroma_db/`, which is excluded from Git. To rebuild it from the CSV:

```powershell
python build_index.py --rebuild
```

The app also has a confirmed rebuild action in its “Ask a question” tab.

## Evaluation and learning demo

Run the normal evaluation after the index is built:

```powershell
python evaluate.py
```

The report prints measured top-1 and top-3 accuracy for the 18 paraphrases, label accuracy for the six related questions, and how many of the six unrelated questions were labeled “Different.” It also prints each prediction. A local run with `all-mpnet-base-v2` measured **18/18 top-1**, **18/18 top-3**, **6/6 related-label accuracy**, and **6/6 unrelated questions labeled “Different.”** The examples are a small, hand-authored demonstration set selected and calibrated against this bank and model; these results are not an independent benchmark or a guarantee of performance on other question banks. Evaluate with your own data and thresholds.

Optional model comparison downloads and evaluates five free models, each with question-only and question-plus-answer text:

```powershell
python evaluate.py --compare-models
```

This optional mode can download several gigabytes of model files. It is separate from normal evaluation.

The small teaching script demonstrates sentence vectors and cosine similarity:

```powershell
python learn_embeddings_step_by_step.py
```

## Labels and customization

Default thresholds in `similarity_engine.py` are:

- Similarity >= `0.55`: **Already asked**
- Similarity >= `0.30` and < `0.55`: **Related**
- Similarity < `0.30`: **Different**

To add or edit questions, update `data/questions.csv` while preserving its four columns and unique IDs, then run `python build_index.py`. The builder upserts current records and removes records whose IDs were deleted from the CSV. To change the embedding model, update `MODEL_NAME` in `similarity_engine.py` and rebuild with `python build_index.py --rebuild`. The rebuild option also refreshes the collection if its stored model differs from the configured model.

Test examples live in `data/test_questions.csv`. Its `scenario` is `paraphrase`, `related`, or `unrelated`; paraphrases require an `expected_question_id`. Update expected IDs and labels when changing the question bank.

## How the search works

1. Embed each bank entry's question and answer with `all-mpnet-base-v2`.
2. Persist the vector, question, and category/answer metadata in a local ChromaDB cosine collection.
3. Embed the student's query with the same model and retrieve its nearest vectors.
4. Convert cosine distance to similarity with `similarity = 1 - distance`.
5. Display a score, answer, category, and label so the student can judge the match.

Cosine similarity is the dot product divided by the product of vector lengths:

```text
cosine(A, B) = (A · B) / (|A| × |B|)
```

## Tests

The focused unit and local-Chroma tests do not download the sentence-transformer model:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q .
```
