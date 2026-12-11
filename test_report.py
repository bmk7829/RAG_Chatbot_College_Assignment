"""CLI test runner that evaluates the RAG pipeline and writes a structured Markdown test report."""
from __future__ import annotations

import argparse
import sys

from eval_suite import (
    DEFAULT_FAQ_TESTS,
    evaluate_end_to_end,
    evaluate_retrieval,
    render_markdown_report,
)
from rag import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    PROVIDER_MODELS,
    LLMConfig,
    LLMConfigurationError,
    RAG,
    load_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG evaluation and generate test_report.md")
    parser.add_argument("--dataset", default="faq.csv", help="Path to CSV or JSON dataset (default: faq.csv)")
    parser.add_argument(
        "--provider",
        default="Groq",
        choices=list(PROVIDER_MODELS.keys()),
        help="Open-weight LLM provider",
    )
    parser.add_argument("--model", default=None, help="Model ID (defaults to provider's recommended model)")
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K, help="Top-k records to retrieve")
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help="Minimum cosine similarity gate")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run offline FAISS retrieval and threshold benchmark without calling an LLM API",
    )
    parser.add_argument("--output", default="test_report.md", help="Output Markdown file path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    df = load_dataset(args.dataset)
    rag = RAG(df)

    if args.retrieval_only:
        ret_df, summary = evaluate_retrieval(rag, cases=DEFAULT_FAQ_TESTS, k=args.k, min_score=args.min_score)
        report = render_markdown_report(ret_df, summary, mode="Retrieval & Threshold Benchmark (Offline)")
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(report)
        print(f"Wrote offline retrieval report to {args.output}")
        print(
            f"Recall@{args.k}: {summary['recall_at_k']:.0%} | "
            f"Layer-1 Refusal Rate: {summary['layer1_refusal_rate']:.0%}"
        )
        return 0

    model = args.model or PROVIDER_MODELS[args.provider][0]
    llm_config = LLMConfig(provider=args.provider, model=model, temperature=0.0)
    try:
        e2e_df, summary = evaluate_end_to_end(
            rag,
            llm_config=llm_config,
            cases=DEFAULT_FAQ_TESTS,
            k=args.k,
            min_score=args.min_score,
        )
    except LLMConfigurationError as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        print("Tip: Run with --retrieval-only to verify FAISS retrieval offline.", file=sys.stderr)
        return 1

    report = render_markdown_report(e2e_df, summary, mode=f"End-to-End RAG ({args.provider} · {model})")
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"Wrote full test report to {args.output}")
    print(
        f"Overall Grounded Accuracy: {summary['overall_accuracy']:.0%} | "
        f"In-Dataset: {summary['in_dataset_accuracy']:.0%} | "
        f"Refusal: {summary['refusal_accuracy']:.0%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
