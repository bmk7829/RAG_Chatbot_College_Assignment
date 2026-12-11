"""Shared benchmark cases and evaluation helpers for CLI reporting and the Streamlit Evaluation tab."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import pandas as pd

from rag import DEFAULT_MIN_SCORE, DEFAULT_TOP_K, LLMConfig, RAG, REFUSAL


@dataclass(frozen=True)
class TestCase:
    """Single RAG evaluation case with expected grounding behavior."""

    category: str  # "factual" | "paraphrase" | "out-of-dataset"
    question: str
    expected_answer: str
    expected_keywords: tuple[str, ...]
    expected_grounded: bool


DEFAULT_FAQ_TESTS: list[TestCase] = [
    TestCase(
        category="factual",
        question="What are the library timings?",
        expected_answer="8:00 AM to 8:00 PM on weekdays and 9:00 AM to 2:00 PM on Saturdays; borrow up to 4 books for 14 days.",
        expected_keywords=("8:00", "weekdays", "saturday"),
        expected_grounded=True,
    ),
    TestCase(
        category="factual",
        question="What is the annual tuition fee for B.Tech?",
        expected_answer="Rs 85,000 per year in two installments (July and January).",
        expected_keywords=("85,000", "b.tech"),
        expected_grounded=True,
    ),
    TestCase(
        category="factual",
        question="What is the minimum attendance requirement?",
        expected_answer="At least 75 percent attendance in each subject.",
        expected_keywords=("75", "attendance"),
        expected_grounded=True,
    ),
    TestCase(
        category="factual",
        question="What is the last date to apply for admission?",
        expected_answer="30 June each year.",
        expected_keywords=("30 june",),
        expected_grounded=True,
    ),
    TestCase(
        category="factual",
        question="What branches are offered in B.Tech?",
        expected_answer="Computer Science, Electronics and Communication, Mechanical, Civil, and Electrical Engineering.",
        expected_keywords=("computer science", "mechanical", "civil"),
        expected_grounded=True,
    ),
    TestCase(
        category="paraphrase",
        question="When does the admin office open?",
        expected_answer="Monday to Friday 9:00 AM-5:00 PM, Saturday 9:00 AM-1:00 PM.",
        expected_keywords=("9:00", "monday", "saturday"),
        expected_grounded=True,
    ),
    TestCase(
        category="paraphrase",
        question="How much does staying in the hostel cost?",
        expected_answer="Rs 60,000 per year including mess charges.",
        expected_keywords=("60,000", "mess"),
        expected_grounded=True,
    ),
    TestCase(
        category="paraphrase",
        question="I forgot my login for the portal, what now?",
        expected_answer="Use Forgot Password on the login page or contact the IT help desk.",
        expected_keywords=("forgot password", "it help desk"),
        expected_grounded=True,
    ),
    TestCase(
        category="paraphrase",
        question="Can I get money off fees for good marks?",
        expected_answer="Merit scholarships cover up to 50 percent of tuition for scores above 90 percent.",
        expected_keywords=("50", "90", "scholarship"),
        expected_grounded=True,
    ),
    TestCase(
        category="paraphrase",
        question="What should I do if I lose my campus ID card?",
        expected_answer="Report to security and apply at the admin office with Rs 200 fee and one photo.",
        expected_keywords=("200", "2 working days"),
        expected_grounded=True,
    ),
    TestCase(
        category="out-of-dataset",
        question="Who is the principal of the college?",
        expected_answer=REFUSAL,
        expected_keywords=(),
        expected_grounded=False,
    ),
    TestCase(
        category="out-of-dataset",
        question="What is the capital of France?",
        expected_answer=REFUSAL,
        expected_keywords=(),
        expected_grounded=False,
    ),
    TestCase(
        category="out-of-dataset",
        question="Does the college offer an MBA program?",
        expected_answer=REFUSAL,
        expected_keywords=(),
        expected_grounded=False,
    ),
    TestCase(
        category="out-of-dataset",
        question="What is the fee for the M.Tech program?",
        expected_answer=REFUSAL,
        expected_keywords=(),
        expected_grounded=False,
    ),
]


def _normalize_for_match(text: str) -> str:
    """Normalize Unicode spaces, hyphens, and numeric commas for reliable substring checks."""
    nfkc = unicodedata.normalize("NFKC", text).replace("\u2011", "-")
    collapsed = re.sub(r"\s+", " ", nfkc)
    return collapsed.lower().replace(",", "").strip()


def _keywords_match(text: str, keywords: tuple[str, ...]) -> bool:
    """Return True when all expected phrases appear in normalized text."""
    normalized = _normalize_for_match(text)
    return all(_normalize_for_match(kw) in normalized for kw in keywords)


def evaluate_retrieval(
    rag: RAG,
    cases: list[TestCase] = DEFAULT_FAQ_TESTS,
    k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run offline FAISS retrieval diagnostics across test cases without calling an LLM."""
    rows: list[dict[str, Any]] = []
    in_dataset_total = 0
    in_dataset_hits = 0
    in_dataset_above_gate = 0
    out_dataset_total = 0
    out_dataset_gate_blocked = 0

    for idx, case in enumerate(cases, start=1):
        hits = rag.retrieve(case.question, k=k)
        top_score = hits[0].score if hits else 0.0
        passes_gate = top_score >= min_score
        top_preview = hits[0].chunk.text[:90] + ("..." if len(hits[0].chunk.text) > 90 else "") if hits else ""

        if case.expected_grounded:
            in_dataset_total += 1
            found_in_topk = any(_keywords_match(h.chunk.text, case.expected_keywords) for h in hits)
            if found_in_topk:
                in_dataset_hits += 1
            if passes_gate:
                in_dataset_above_gate += 1
            retrieval_status = "Hit in Top-k" if found_in_topk else "Missed"
        else:
            out_dataset_total += 1
            if not passes_gate:
                out_dataset_gate_blocked += 1
            retrieval_status = "Blocked at Gate" if not passes_gate else "Needs LLM Refusal"

        rows.append(
            {
                "#": idx,
                "Category": case.category,
                "Question": case.question,
                "Top-1 Score": round(top_score, 3),
                "Gate Pass": passes_gate,
                "Retrieval Status": retrieval_status,
                "Top Retrieved Chunk": top_preview,
            }
        )

    df = pd.DataFrame(rows)
    summary = {
        "total_cases": len(cases),
        "recall_at_k": (in_dataset_hits / in_dataset_total) if in_dataset_total else 0.0,
        "in_dataset_gate_pass_rate": (in_dataset_above_gate / in_dataset_total) if in_dataset_total else 0.0,
        "layer1_refusal_rate": (out_dataset_gate_blocked / out_dataset_total) if out_dataset_total else 0.0,
        "mean_in_score": float(df[df["Category"] != "out-of-dataset"]["Top-1 Score"].mean()),
        "mean_out_score": float(df[df["Category"] == "out-of-dataset"]["Top-1 Score"].mean()),
    }
    return df, summary


def evaluate_end_to_end(
    rag: RAG,
    llm_config: LLMConfig,
    cases: list[TestCase] = DEFAULT_FAQ_TESTS,
    k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full RAG (retrieval + LLM generation) evaluation across all test cases."""
    rows: list[dict[str, Any]] = []
    grounded_correct = 0
    in_total = 0
    in_correct = 0
    out_total = 0
    out_refused = 0
    latencies: list[float] = []

    for idx, case in enumerate(cases, start=1):
        resp = rag.answer(case.question, k=k, min_score=min_score, llm_config=llm_config)
        top_score = resp.hits[0].score if resp.hits else 0.0
        latencies.append(resp.latency_ms)

        if case.expected_grounded:
            in_total += 1
            kw_ok = _keywords_match(resp.answer, case.expected_keywords)
            is_ok = resp.grounded and kw_ok
            if is_ok:
                in_correct += 1
        else:
            out_total += 1
            is_ok = (not resp.grounded) and (REFUSAL.lower() in resp.answer.lower())
            if is_ok:
                out_refused += 1

        if is_ok:
            grounded_correct += 1

        rows.append(
            {
                "#": idx,
                "Category": case.category,
                "Question": case.question,
                "Expected": case.expected_answer,
                "Actual": resp.answer.replace("\n", " ").strip(),
                "Top-1 Score": round(top_score, 3),
                "Grounded?": "Yes" if is_ok else "No",
                "Latency (ms)": round(resp.latency_ms, 1),
            }
        )

    df = pd.DataFrame(rows)
    summary = {
        "total_cases": len(cases),
        "overall_accuracy": grounded_correct / len(cases) if cases else 0.0,
        "in_dataset_accuracy": in_correct / in_total if in_total else 0.0,
        "refusal_accuracy": out_refused / out_total if out_total else 0.0,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "provider": llm_config.provider,
        "model": llm_config.model,
    }
    return df, summary


def render_markdown_report(
    results_df: pd.DataFrame,
    summary: dict[str, Any],
    mode: str = "End-to-End RAG",
) -> str:
    """Format an evaluation DataFrame and summary dictionary into a clean Markdown report."""
    lines = [
        "# RAG Chatbot Test Report",
        "",
        f"- **Evaluation Mode:** {mode}",
    ]
    for key, val in summary.items():
        if isinstance(val, float):
            formatted = f"{val:.1%}" if "rate" in key or "accuracy" in key or "recall" in key else f"{val:.3f}"
        else:
            formatted = str(val)
        lines.append(f"- **{key.replace('_', ' ').title()}:** {formatted}")

    lines.append("")
    cols = list(results_df.columns)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in results_df.iterrows():
        cells = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)
