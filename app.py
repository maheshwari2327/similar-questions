"""Streamlit interface for the Ask-Once similar question finder."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from similarity_engine import (
    DUPLICATE_THRESHOLD,
    MODEL_NAME,
    PERSIST_DIRECTORY,
    build_index,
    compare_sentences,
    find_duplicate_pairs,
    get_collection,
    label_similarity,
    load_embedding_model,
    load_question_bank,
    project_embeddings,
    query_questions,
)

ROOT = Path(__file__).resolve().parent
BANK_PATH = ROOT / "data" / "questions.csv"


@st.cache_resource
def get_model(model_name: str):
    return load_embedding_model(model_name)


@st.cache_resource
def open_collection():
    return get_collection(PERSIST_DIRECTORY, MODEL_NAME)


@st.cache_data(max_entries=32)
def cached_search(question: str, category: str, top_k: int, revision: int):
    return query_questions(
        question,
        open_collection(),
        get_model(MODEL_NAME),
        top_k=top_k,
        category=category,
    )


@st.cache_data(max_entries=4)
def cached_projection(records: list[dict[str, str]], query: str):
    return project_embeddings(pd.DataFrame(records), get_model(MODEL_NAME), query or None)


@st.cache_data(max_entries=4)
def cached_duplicates(records: list[dict[str, str]], threshold: float):
    return find_duplicate_pairs(pd.DataFrame(records), get_model(MODEL_NAME), threshold)


st.set_page_config(
    page_title="Ask-Once | Similar question finder",
    page_icon=":material/search:",
    layout="wide",
)
st.title("Ask-Once")
st.subheader("Find similar questions by meaning, not just by words")
st.caption(
    "Search a local collection of study questions. Similarity is a useful clue, "
    "not an automatic decision that two questions are duplicates."
)

try:
    question_bank = load_question_bank(BANK_PATH)
    collection = open_collection()
    if collection.count() == 0:
        with st.spinner("First launch: loading the CPU embedding model and building the local index…"):
            progress = st.progress(0, text="Preparing question embeddings")
            build_index(
                question_bank,
                PERSIST_DIRECTORY,
                MODEL_NAME,
                embedder=get_model(MODEL_NAME),
                progress=lambda done, total: progress.progress(
                    done / total, text=f"Indexing questions: {done}/{total}"
                ),
            )
            open_collection.clear()
            collection = open_collection()
        st.success(f"Local index ready with {collection.count()} questions.")
except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
    st.error(f"Could not prepare the question index: {exc}")
    st.stop()

records = question_bank.to_dict(orient="records")
categories = ["All categories", *sorted(question_bank["category"].unique())]
if "index_revision" not in st.session_state:
    st.session_state["index_revision"] = 0

ask_tab, keyword_tab, compare_tab, map_tab, duplicate_tab, guide_tab = st.tabs(
    [
        "Ask a question",
        "Keyword vs meaning",
        "Compare two questions",
        "Embedding map",
        "Duplicate finder",
        "How it works",
    ]
)

with ask_tab:
    st.header("Ask a question")
    st.write("Search the question bank and review the closest answers.")
    with st.form("question_search"):
        query = st.text_area(
            "Your question",
            placeholder="For example: Why does my model do well on training data but poorly on new examples?",
            height=90,
        )
        selected_category = st.selectbox("Category", categories, key="search_category")
        top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)
        search_submitted = st.form_submit_button("Find similar questions", type="primary")
    if search_submitted:
        try:
            with st.spinner("Searching the local question index…"):
                results = cached_search(
                    query, selected_category, top_k, st.session_state["index_revision"]
                )
            if not results:
                st.info("No questions matched this category. Try another category or choose all categories.")
            for result in results:
                with st.container(border=True):
                    badge_color = {
                        "Already asked": "green",
                        "Related": "orange",
                        "Different": "gray",
                    }[result["label"]]
                    st.badge(result["label"], color=badge_color)
                    st.markdown(f"### {result['question']}")
                    st.caption(
                        f"{result['category']} · Similarity {result['similarity']:.3f} · "
                        f"Question {result['id']}"
                    )
                    st.write(result["answer"])
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Search could not be completed: {exc}")

    with st.expander("Rebuild the local index"):
        st.write("Re-embed every question and replace the current local collection.")
        with st.form("rebuild_index"):
            confirm_rebuild = st.checkbox("I understand this will replace the existing index.")
            rebuild_submitted = st.form_submit_button("Rebuild index")
        if rebuild_submitted:
            if not confirm_rebuild:
                st.warning("Confirm the rebuild before continuing.")
            else:
                try:
                    with st.spinner("Rebuilding the local question index…"):
                        progress = st.progress(0, text="Preparing question embeddings")
                        count = build_index(
                            question_bank,
                            PERSIST_DIRECTORY,
                            MODEL_NAME,
                            embedder=get_model(MODEL_NAME),
                            rebuild=True,
                            progress=lambda done, total: progress.progress(
                                done / total, text=f"Indexing questions: {done}/{total}"
                            ),
                        )
                    open_collection.clear()
                    st.cache_data.clear()
                    st.session_state["index_revision"] += 1
                    st.success(f"Index rebuilt with {count} questions.")
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(f"Index rebuild failed: {exc}")

with keyword_tab:
    st.header("Keyword vs meaning")
    st.write(
        "Keyword matching is a simple baseline that looks for shared words. "
        "Semantic search compares embeddings and can find differently worded questions."
    )
    with st.form("keyword_comparison"):
        comparison_query = st.text_input(
            "Question to compare",
            placeholder="How can I prevent my model from memorizing examples?",
        )
        comparison_category = st.selectbox(
            "Category for this comparison", categories, key="keyword_category"
        )
        compare_submitted = st.form_submit_button("Compare searches")
    if compare_submitted:
        if not comparison_query.strip():
            st.warning("Enter a question to compare.")
        else:
            query_tokens = set(re.findall(r"\b[a-z0-9]+\b", comparison_query.casefold()))
            candidates = question_bank
            if comparison_category != "All categories":
                candidates = candidates[candidates["category"] == comparison_category]
            keyword_rows = []
            for row in candidates.to_dict(orient="records"):
                words = set(re.findall(r"\b[a-z0-9]+\b", row["question"].casefold()))
                overlap = len(query_tokens & words)
                if overlap:
                    keyword_rows.append((overlap / max(len(query_tokens), 1), row))
            keyword_rows.sort(key=lambda item: item[0], reverse=True)
            try:
                semantic_rows = cached_search(
                    comparison_query,
                    comparison_category,
                    3,
                    st.session_state["index_revision"],
                )
                keyword_column, semantic_column = st.columns(2)
                with keyword_column:
                    st.subheader("Keyword baseline")
                    if not keyword_rows:
                        st.info("No shared keywords were found.")
                    for score, row in keyword_rows[:3]:
                        with st.container(border=True):
                            st.caption(f"Word overlap: {score:.2f} · {row['category']}")
                            st.markdown(f"**{row['question']}**")
                with semantic_column:
                    st.subheader("Semantic search")
                    for row in semantic_rows:
                        with st.container(border=True):
                            st.caption(
                                f"{row['label']} · Similarity: {row['similarity']:.3f} · "
                                f"{row['category']}"
                            )
                            st.markdown(f"**{row['question']}**")
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Comparison could not be completed: {exc}")

with compare_tab:
    st.header("Compare two questions")
    with st.form("compare_questions"):
        first_sentence = st.text_input("First sentence", placeholder="I love dogs.")
        second_sentence = st.text_input("Second sentence", placeholder="I adore puppies.")
        compare_sentences_submitted = st.form_submit_button("Calculate similarity")
    if compare_sentences_submitted:
        if not first_sentence.strip() or not second_sentence.strip():
            st.warning("Enter both sentences before comparing.")
        else:
            try:
                with st.spinner("Comparing sentence embeddings…"):
                    similarity = compare_sentences(
                        first_sentence, second_sentence, get_model(MODEL_NAME)
                    )
                st.metric("Cosine similarity", f"{similarity:.3f}")
                st.caption(
                    "Higher values indicate closer embedding directions. The score measures "
                    "semantic closeness, not whether the sentences express exactly the same claim."
                )
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Comparison could not be completed: {exc}")

with map_tab:
    st.header("Embedding map")
    st.write(
        "PCA projects the bank’s high-dimensional question-and-answer vectors onto two axes. "
        "Nearby points can share a topic without asking the same thing."
    )
    with st.form("embedding_map"):
        map_query = st.text_input("Optional question to plot", placeholder="Type a question to add a star")
        map_submitted = st.form_submit_button("Create embedding map")
    if map_submitted:
        try:
            with st.spinner("Projecting question embeddings into two dimensions…"):
                points = cached_projection(records, map_query)
            frame = pd.DataFrame(points)
            frame["point type"] = frame["is_query"].map(
                {True: "Your question", False: "Question bank"}
            )
            figure = px.scatter(
                frame,
                x="x",
                y="y",
                color="category",
                symbol="point type",
                hover_name="question",
                hover_data={"id": True, "x": False, "y": False},
                title="Question embeddings projected with PCA",
            )
            st.plotly_chart(
                figure,
                width="stretch",
                alt="Question bank embeddings grouped by category in a two-dimensional PCA map",
            )
            st.caption("PCA axes are projections, not direct similarity scores.")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Could not create the embedding map: {exc}")

with duplicate_tab:
    st.header("Duplicate finder")
    st.write(
        f"Compare each unique pair from {len(question_bank)} questions "
        f"({len(question_bank) * (len(question_bank) - 1) // 2:,} possible pairs)."
    )
    duplicate_threshold = st.slider(
        "Minimum cosine similarity",
        min_value=0.30,
        max_value=0.95,
        value=float(DUPLICATE_THRESHOLD),
        step=0.01,
        help="Higher thresholds show only pairs with closer embedding directions.",
    )
    if st.button("Find similar pairs", type="primary"):
        try:
            with st.spinner("Comparing unique question pairs…"):
                pairs = cached_duplicates(records, duplicate_threshold)
            if not pairs:
                st.info("No pairs met this threshold. Lower it to explore more related questions.")
            for pair in pairs:
                with st.container(border=True):
                    st.caption(
                        f"Cosine similarity: {pair['similarity']:.3f} · "
                        f"{label_similarity(pair['similarity'])}"
                    )
                    st.markdown(f"**{pair['id_1']}** — {pair['question_1']}")
                    st.markdown(f"**{pair['id_2']}** — {pair['question_2']}")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Duplicate search could not be completed: {exc}")

with guide_tab:
    st.header("How it works")
    st.code(
        "question + answer → embedding model → vector → ChromaDB\n"
        "student question → same model → query vector → nearest neighbours\n"
        "cosine distance → similarity score → human-reviewed label",
        language="text",
    )
    st.markdown(
        """
1. **Embed:** each bank entry is represented by its question and answer. The model produces a 768-dimensional vector.
2. **Store:** ChromaDB persists those vectors, questions, and category/answer metadata locally.
3. **Query:** a student's question is embedded with the same model and searched against the collection.
4. **Score:** ChromaDB uses cosine distance; Ask-Once converts it to similarity with `similarity = 1 - distance`.
5. **Label:** scores at or above **0.55** are “Already asked”; scores from **0.30** up to **0.55** are “Related”; lower scores are “Different.”

Cosine similarity compares vector directions:

`cosine(A, B) = (A · B) / (|A| × |B|)`

Embeddings reflect semantic closeness and topic, not guaranteed duplicate intent. Opposite ideas such as overfitting and underfitting can still score as related. Review the question and answer before deciding whether two questions are duplicates.
"""
    )
