"""Score the passage search on test_set_v2.csv (72 questions) or, with --fresh, test_set_v3.csv (30).

test_set_v2.csv showed that tables were hard to find, which led to passages.py. Because those questions
shaped the fix, the unbiased score is the one from --fresh.

The original eval_set.csv (33 questions) was used to choose the search method, the number of chunks
and the synonyms, so it works as a development set. This set is the independent check.

Run from the project folder:
    python 4_evaluation/run_test_v2.py --retrieval-only    # search only: free, no Groq key needed
    python 4_evaluation/run_test_v2.py                     # search + answers (needs GROQ_API_KEY)

Answers are saved after every question. If Groq's free-tier limit stops the run, run the same
command again later and it continues where it stopped.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "4_evaluation"
sys.path.insert(0, str(ROOT / "3_rag"))

TEST_FILE = EVAL_DIR / "test_set_v2.csv"
# Own files for the passage search, so earlier results (test_v2_*.csv) are kept for comparison
ANSWERS_FILE = EVAL_DIR / "passages_answers.csv"
RETRIEVAL_FILE = EVAL_DIR / "passages_retrieval.csv"
SUMMARY_FILE = EVAL_DIR / "passages_summary.json"
SYSTEMS = {"passages": ("hybrid_rerank", 10)}

# Groq list price in US dollars per million tokens (input, output) for gpt-oss-120b, December 2026.
# Check https://groq.com/pricing before quoting the cost: it changed on December 1.
PRICE = (0.33, 0.71)

# Same wording as the judge in evaluation.ipynb, so scores are graded the same way
JUDGE_SYSTEM = (
    "You grade a chatbot's answer against a reference answer.\n"
    "The answer is correct if it states the same fact as the reference. Ignore wording and formatting;\n"
    "numbers in different units or formats count as equal (e.g. 4.5 billion = 4,500 million).\n"
    "If the chatbot says it couldn't find the answer, it is incorrect.\n"
    'Reply with JSON only: {"correct": true} or {"correct": false}'
)


def relevant_chunks(row, chunks):
    """The source chunk, plus any chunk of the same company containing the answer text.
    Short answers like "19%" appear in many unrelated places, so only the source chunk counts for them."""
    relevant = {row["source_chunk"]}
    text = re.sub(r"^\$|\s*million$|^approximately ", "", row["answer"]).lower()
    if len(text) >= 6:
        same_company = chunks[chunks["ticker"] == row["ticker"]]
        hits = same_company["text"].str.lower().str.contains(text, regex=False)
        relevant |= set(same_company.loc[hits, "chunk_id"])
    return relevant


def parse_verdict(reply):
    """True/False from the judge, or None when its reply has no verdict (never silently 'wrong')."""
    match = re.search(r'"correct"\s*:\s*(true|false)', reply.lower())
    return None if match is None else match.group(1) == "true"


def score_retrieval(test, retriever):
    rows = []
    for row in test[test["type"] == "in_scope"].to_dict("records"):
        relevant = relevant_chunks(row, retriever.chunks)
        for system, (method, k) in SYSTEMS.items():
            found = retriever.search(row["question"], k=k, method=method)
            rank = next((i for i, c in enumerate(found, 1) if c in relevant), None)
            rows.append({"system": system, "question": row["question"], "category": row["category"],
                         "found": rank is not None, "rank": rank})
    result = pd.DataFrame(rows)
    result.to_csv(RETRIEVAL_FILE, index=False)
    return result


def score_answers(test, retriever):
    from rag_pipeline import NOT_FOUND, generate_answer_with_usage, load_llm

    answer_llm, judge_llm = load_llm(), load_llm("openai/gpt-oss-20b")
    rows = pd.read_csv(ANSWERS_FILE).to_dict("records") if ANSWERS_FILE.exists() else []
    done = {(r["system"], r["question"]) for r in rows}
    total = len(test) * len(SYSTEMS)
    for system, (method, k) in reversed(SYSTEMS.items()):      # the final system first
        for row in test.to_dict("records"):
            if (system, row["question"]) in done:
                continue
            start = time.perf_counter()
            sources = retriever.get_chunks(retriever.search(row["question"], k=k, method=method))
            search_seconds = round(time.perf_counter() - start, 3)
            answer, usage = generate_answer_with_usage(answer_llm, row["question"], sources)
            refused = NOT_FOUND.lower().rstrip(".") in answer.lower()
            if row["type"] == "out_of_scope" or refused:
                correct = refused and row["type"] == "out_of_scope"
            else:
                prompt = (f"Question: {row['question']}\nReference answer: {row['answer']}\n"
                          f"Chatbot answer: {answer}")
                correct = parse_verdict(judge_llm.invoke([("system", JUDGE_SYSTEM), ("human", prompt)]).content)
                if correct is None:
                    print("  judge gave no verdict, skipped; run again to retry:", row["question"])
                    continue
            rows.append({"system": system, **row, "chatbot_answer": answer, "refused": refused,
                         "correct": correct, "sources": [s["chunk_id"] for s in sources],
                         "search_seconds": search_seconds, **usage})
            pd.DataFrame(rows).to_csv(ANSWERS_FILE, index=False)
            print(f"{len(rows):3d}/{total} {system:8s} correct={correct}  {row['question']}")
    return pd.DataFrame(rows)


def cost_and_speed(answers):
    """Average cost and time per question, from the questions where they were recorded."""
    if "input_tokens" not in answers or answers["input_tokens"].isna().all():
        return None
    a = answers.dropna(subset=["input_tokens"])
    cost = (a["input_tokens"] * PRICE[0] + a["output_tokens"] * PRICE[1]) / 1e6
    seconds = a["search_seconds"] + a["llm_seconds"]
    return {"questions": len(a), "input_tokens": round(a["input_tokens"].mean()),
            "output_tokens": round(a["output_tokens"].mean()), "cost_usd_per_1000_questions": round(cost.mean() * 1000, 2),
            "median_seconds": round(seconds.median(), 2), "p95_seconds": round(seconds.quantile(0.95), 2)}


def summarize(test, retrieval, answers=None):
    summary = {"questions": len(test), "retrieval_hit_rate": retrieval.groupby("system")["found"].mean().round(3).to_dict()}
    if answers is not None and len(answers):
        summary["answers"] = {}
        for system, group in answers.groupby("system"):
            ok = group["correct"].astype(bool)
            in_scope = group["type"] == "in_scope"
            summary["answers"][system] = {
                "scored": len(group), "complete": len(group) == len(test),
                "overall_accuracy": round(ok.mean(), 3),
                "in_scope_accuracy": round(ok[in_scope].mean(), 3) if in_scope.any() else None,
                "wrongly_refused": round(group.loc[in_scope, "refused"].astype(bool).mean(), 3) if in_scope.any() else None,
                "out_of_scope_refused": round(ok[~in_scope].mean(), 3) if (~in_scope).any() else None,
                "accuracy_by_category": ok.groupby(group["category"]).mean().round(3).to_dict(),
                "cost_and_speed": cost_and_speed(group),
            }
    SUMMARY_FILE.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="skip the Groq part")
    parser.add_argument("--fresh", action="store_true",
                        help="use test_set_v3.csv: 30 new questions, to run ONCE when the search is final")
    args = parser.parse_args()
    if args.fresh:
        global TEST_FILE, ANSWERS_FILE, RETRIEVAL_FILE, SUMMARY_FILE
        TEST_FILE = EVAL_DIR / "test_set_v3.csv"
        ANSWERS_FILE, RETRIEVAL_FILE, SUMMARY_FILE = (
            EVAL_DIR / f"fresh_{name}" for name in ("answers.csv", "retrieval.csv", "summary.json"))

    from rag_pipeline import Retriever

    test = pd.read_csv(TEST_FILE)
    retriever = Retriever()
    retrieval = score_retrieval(test, retriever)
    summary = summarize(test, retrieval)
    print("Retrieval:", summary["retrieval_hit_rate"])
    if not args.retrieval_only:
        try:
            score_answers(test, retriever)
        finally:       # also save a summary when a rate limit interrupts the run
            if ANSWERS_FILE.exists():
                summary = summarize(test, retrieval, pd.read_csv(ANSWERS_FILE))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
