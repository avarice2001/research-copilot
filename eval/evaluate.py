"""
eval/evaluate.py
----------------
Evaluation script for Research Copilot.

Runs all 10 test questions against all 4 prompt strategies,
measures performance metrics, and generates a comparison CSV.

Usage:
    python eval/evaluate.py

Output:
    eval/results/evaluation_results.csv
    eval/results/strategy_comparison.csv
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from src.retrieval import retrieve
from src.generation import generate_response, build_history

QUESTIONS_FILE = Path(__file__).parent / "test_questions.json"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_test_questions() -> list:
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"]


def evaluate_question(question_text: str, strategy: int, top_k: int = 5) -> dict:
    """Run a single question with a specific strategy and return metrics."""
    chunks = retrieve(query=question_text, top_k=top_k)

    if not chunks:
        return {
            "error": "No chunks retrieved",
            "answer": "",
            "citations": [],
            "total_tokens": 0,
            "latency_seconds": 0,
            "strategy_name": f"Strategy {strategy}",
        }

    result = generate_response(
        query=question_text,
        chunks=chunks,
        history=[],
        strategy=strategy,
    )

    return {
        "answer": result.answer,
        "citations": result.citations,
        "total_tokens": result.total_tokens,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_seconds": result.latency_seconds,
        "strategy_name": result.strategy_name,
        "chunks_retrieved": len(chunks),
        "error": None,
    }


def check_keywords(answer: str, keywords: list) -> dict:
    """Check how many expected keywords appear in the answer."""
    answer_lower = answer.lower()
    found = [kw for kw in keywords if kw.lower() in answer_lower]
    return {
        "keywords_found": len(found),
        "keywords_total": len(keywords),
        "keyword_coverage": round(len(found) / max(len(keywords), 1), 2),
        "found_keywords": found,
    }


def run_evaluation(strategies: list = None, top_k: int = 5):
    """
    Run full evaluation across all questions and strategies.

    Args:
        strategies: List of strategy numbers (default: [1, 2, 3, 4]).
        top_k: Number of chunks to retrieve per question.
    """
    if strategies is None:
        strategies = [1, 2, 3, 4]

    questions = load_test_questions()
    all_results = []
    strategy_summary = {s: {"total_tokens": 0, "latency": 0, "keyword_coverage": 0, "count": 0}
                        for s in strategies}

    print(f"\nEvaluating {len(questions)} questions × {len(strategies)} strategies...")
    print("=" * 60)

    for q in questions:
        q_id = q["id"]
        q_text = q["question"]
        q_type = q["type"]
        expected_keywords = q.get("expected_keywords", [])

        print(f"\n[{q_id}] {q_text[:60]}...")

        for strategy in strategies:
            print(f"  Strategy {strategy}... ", end="", flush=True)

            try:
                metrics = evaluate_question(q_text, strategy=strategy, top_k=top_k)
                kw_metrics = check_keywords(metrics["answer"], expected_keywords)

                row = {
                    "question_id": q_id,
                    "question_type": q_type,
                    "question": q_text,
                    "strategy": strategy,
                    "strategy_name": metrics["strategy_name"],
                    "total_tokens": metrics["total_tokens"],
                    "prompt_tokens": metrics["prompt_tokens"],
                    "completion_tokens": metrics["completion_tokens"],
                    "latency_seconds": round(metrics["latency_seconds"], 3),
                    "chunks_retrieved": metrics["chunks_retrieved"],
                    "keywords_found": kw_metrics["keywords_found"],
                    "keywords_total": kw_metrics["keywords_total"],
                    "keyword_coverage": kw_metrics["keyword_coverage"],
                    "citations_count": len(metrics["citations"]),
                    "answer_length": len(metrics["answer"]),
                    "error": metrics.get("error", ""),
                }
                all_results.append(row)

                # Update summary
                summary = strategy_summary[strategy]
                summary["total_tokens"] += metrics["total_tokens"]
                summary["latency"] += metrics["latency_seconds"]
                summary["keyword_coverage"] += kw_metrics["keyword_coverage"]
                summary["count"] += 1

                print(f"OK ({metrics['latency_seconds']:.2f}s, {metrics['total_tokens']} tokens)")

            except Exception as e:
                print(f"ERROR: {e}")
                all_results.append({
                    "question_id": q_id,
                    "question_type": q_type,
                    "question": q_text,
                    "strategy": strategy,
                    "error": str(e),
                })

            # Brief pause to avoid rate limits
            time.sleep(0.5)

    # ── Save detailed results ─────────────────────────────────────────────────
    results_file = RESULTS_DIR / "evaluation_results.csv"
    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(results_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nDetailed results saved to: {results_file}")

    # ── Save strategy comparison ──────────────────────────────────────────────
    comparison_rows = []
    for strategy, summary in strategy_summary.items():
        n = max(summary["count"], 1)
        comparison_rows.append({
            "strategy": strategy,
            "strategy_name": f"Strategy {strategy}",
            "avg_total_tokens": round(summary["total_tokens"] / n),
            "avg_latency_seconds": round(summary["latency"] / n, 3),
            "avg_keyword_coverage": round(summary["keyword_coverage"] / n, 3),
            "questions_evaluated": summary["count"],
        })

    comparison_file = RESULTS_DIR / "strategy_comparison.csv"
    if comparison_rows:
        with open(comparison_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=comparison_rows[0].keys())
            writer.writeheader()
            writer.writerows(comparison_rows)
        print(f"Strategy comparison saved to: {comparison_file}")

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STRATEGY COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Strategy':<40} {'Avg Tokens':>12} {'Avg Latency':>12} {'Keyword Cov':>12}")
    print("-" * 76)
    for row in comparison_rows:
        print(
            f"{row['strategy_name']:<40} "
            f"{row['avg_total_tokens']:>12} "
            f"{row['avg_latency_seconds']:>12.3f}s "
            f"{row['avg_keyword_coverage']:>12.1%}"
        )

    return all_results, comparison_rows


if __name__ == "__main__":
    run_evaluation()
