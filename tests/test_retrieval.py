"""Search quality with the real embedding and reranker models (about 200 MB, downloaded once). No API key.

Fails if a change makes the right chunk harder to find than the README says.
"""
import re

import pandas as pd
import pytest

from rag_pipeline import ROOT, Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def is_relevant(chunk_id, row, chunks):
    """The source chunk, or a chunk of the same company that contains the answer text."""
    text = re.sub(r"^\$|\s*(million|billion)$|^approximately ", "", row.answer).lower()
    same_text = len(text) >= 6 and text in chunks.at[chunk_id, "text"].lower()
    return chunk_id == row.source_chunk or (chunks.at[chunk_id, "ticker"] == row.ticker and same_text)


def test_the_right_chunk_is_in_the_top_10(retriever):
    test = pd.read_csv(ROOT / "4_evaluation" / "eval_set.csv").query("type == 'in_scope'")
    found = [any(is_relevant(c, row, retriever.chunks) for c in retriever.search(row.question, k=10))
             for row in test.itertuples()]
    assert sum(found) / len(found) >= 0.88, test["question"][[not f for f in found]].tolist()


def test_only_the_named_company_is_searched(retriever):
    assert {c.split("_")[0] for c in retriever.search("What is Tesla's total revenue?", k=10)} == {"TSLA"}


def test_two_companies_get_results_each(retriever):
    tickers = [c.split("_")[0] for c in retriever.search("Compare Apple and Microsoft net income", k=5)]
    assert tickers.count("AAPL") == tickers.count("MSFT") == 5


def test_a_casual_question_finds_the_income_statement(retriever):
    top = retriever.get_chunks(retriever.search("Apple profit", k=3))
    assert any("net income" in c["text"].lower() for c in top)
