"""Question handling, prompt building and the published numbers. No models, no API key."""
from pathlib import Path

import pandas as pd
import pytest

from rag_pipeline import (ALIASES, CHUNKS_FILE, COMPANIES, NOT_FOUND, PROMPT, detect_companies, expand_query,
                          format_context, generate_answer, tokenize)

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "4_evaluation"


@pytest.mark.parametrize("question, tickers", [
    ("What was Apple's revenue?", ["AAPL"]),
    ("Compare AWS and Azure growth", ["AMZN", "MSFT"]),
    ("What is the weather?", []),
    ("How many pineapples were sold?", []),            # whole words only
])
def test_companies_are_detected(question, tickers):
    assert detect_companies(question) == tickers


def test_every_alias_points_to_a_known_company():
    assert set(ALIASES.values()) == set(COMPANIES)


@pytest.mark.parametrize("question, expected", [
    ("Apple profit", "Apple profit (net income)"),
    ("Apple profit and earnings", "Apple profit and earnings (net income)"),   # added once
    ("What were Apple's net sales?", "What were Apple's net sales?"),          # already report wording
    ("Tesla risk factors", "Tesla risk factors"),
])
def test_everyday_words_get_report_wording(question, expected):
    assert expand_query(question) == expected


def test_tokenize_keeps_numbers():
    assert tokenize("Total net sales | 478,834") == ["total", "net", "sales", "478", "834"]


CHUNK = {"chunk_id": "AAPL_1", "ticker": "AAPL", "section": "Item 8", "text": "Net income | 100"}


def test_the_prompt_carries_the_context_and_the_rules():
    system, human = PROMPT.format_messages(context=format_context([CHUNK]), question="Net income?")
    assert "[AAPL_1] (AAPL, Item 8)\nNet income | 100" in system.content
    assert "ONLY the context" in system.content and NOT_FOUND in system.content
    assert human.content == "Net income?"


def test_citation_brackets_are_unified():
    answer = generate_answer(lambda _: type("Reply", (), {"content": "100【AAPL_1】"}), "Net income?", [CHUNK])
    assert answer == "100[AAPL_1]"


def test_chunks_are_complete():
    chunks = pd.read_csv(CHUNKS_FILE)
    assert len(chunks) == 1633 and chunks["chunk_id"].is_unique
    assert set(chunks["ticker"]) == set(COMPANIES)
    assert chunks[["text", "section"]].notna().all().all()


def test_test_set_points_to_real_chunks():
    test, chunks = pd.read_csv(EVAL / "eval_set.csv"), pd.read_csv(CHUNKS_FILE).set_index("chunk_id")
    in_scope = test[test["type"] == "in_scope"]
    assert len(in_scope) == 27 and (test["type"] == "out_of_scope").sum() == 6
    assert (chunks.loc[in_scope["source_chunk"], "ticker"].to_numpy() == in_scope["ticker"].to_numpy()).all()


def test_readme_accuracy_matches_the_saved_answers():
    answers = pd.read_csv(EVAL / "answers_hybrid_rerank_k10.csv")
    correct = answers["correct"].astype(bool)
    in_scope = answers["type"] == "in_scope"
    readme = (ROOT / "README.md").read_text()
    assert f"**{correct.mean():.1%}**" in readme
    assert f"**{correct[in_scope].mean():.1%}**" in readme
    assert correct[~in_scope].all()
