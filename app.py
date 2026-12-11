"""Streamlit UI for the Grounded Dataset RAG Chatbot."""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from eval_suite import (
    DEFAULT_FAQ_TESTS,
    evaluate_end_to_end,
    evaluate_retrieval,
    render_markdown_report,
)
from rag import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    EMBED_MODELS,
    PROVIDER_MODELS,
    SYSTEM_PROMPT,
    DatasetStats,
    LLMConfig,
    LLMConfigurationError,
    RAG,
    RAGResponse,
    list_groq_models,
    list_ollama_models,
    load_dataset_with_stats,
    load_embedder,
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_FAQ_PATH = APP_DIR / "faq.csv"
SAMPLE_COURSES_PATH = APP_DIR / "sample_courses.json"


st.set_page_config(
    page_title="Grounded Dataset RAG Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .hero-box {
            padding: 1rem 1.25rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.08), rgba(16, 185, 129, 0.06));
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0;
        }
        .hero-sub {
            font-size: 0.92rem;
            opacity: 0.85;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }
        .badge-grounded {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.35);
            margin-bottom: 0.45rem;
        }
        .badge-refused {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(245, 158, 11, 0.16);
            color: #d97706;
            border: 1px solid rgba(245, 158, 11, 0.35);
            margin-bottom: 0.45rem;
        }
        .badge-error {
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(239, 68, 68, 0.15);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.35);
            margin-bottom: 0.45rem;
        }
        .hit-card {
            padding: 0.65rem 0.85rem;
            border-radius: 8px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: rgba(128, 128, 128, 0.05);
            margin-bottom: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _safe_secret(key: str) -> str:
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


@st.cache_resource(show_spinner="Loading SentenceTransformer embedding model…")
def get_cached_embedder(model_name: str):
    return load_embedder(model_name)


@st.cache_resource(show_spinner="Indexing dataset in FAISS…")
def build_cached_rag(
    raw_bytes: bytes,
    filename: str,
    embed_model: str,
) -> tuple[RAG, DatasetStats]:
    df, stats = load_dataset_with_stats(io.BytesIO(raw_bytes), filename=filename)
    embedder = get_cached_embedder(embed_model)
    rag_engine = RAG(df, embed_model=embed_model, embedder=embedder)
    return rag_engine, stats


@st.cache_data(ttl=120, show_spinner=False)
def get_cached_groq_models(api_key: str) -> list[str]:
    return list_groq_models(api_key)


def _has_credentials(config: LLMConfig) -> tuple[bool, str]:
    if config.provider == "Groq":
        has_key = bool((config.api_key or "").strip() or os.getenv("GROQ_API_KEY", "").strip() or _safe_secret("GROQ_API_KEY"))
        return has_key, "Ready" if has_key else "GROQ_API_KEY needed"
    if config.provider == "Hugging Face":
        has_key = bool(
            (config.api_key or "").strip()
            or os.getenv("HF_TOKEN", "").strip()
            or os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
            or _safe_secret("HF_TOKEN")
        )
        return has_key, "Ready" if has_key else "HF_TOKEN needed"
    if config.provider == "Ollama":
        models = list_ollama_models(config.base_url, timeout=0.8)
        if models:
            return True, f"Connected ({len(models)} local models)"
        return False, "Ollama server not detected locally"
    return False, "Unknown provider"


def _export_chat_markdown(messages: list[dict[str, Any]]) -> str:
    lines = ["# RAG Chatbot Conversation Export", ""]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"### {role}")
        lines.append(msg["content"])
        if msg.get("hits"):
            lines.append("")
            lines.append("**Retrieved Sources:**")
            for h in msg["hits"]:
                lines.append(f"- `[{h.rank}]` (score `{h.score:.3f}`, row `{h.chunk.row_index}`): {h.chunk.text}")
        lines.append("")
    return "\n".join(lines)


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("1. Dataset Source")
        dataset_choice = st.radio(
            "Choose dataset",
            [
                "College FAQ (faq.csv)",
                "Courses Catalog (sample_courses.json)",
                "Upload CSV / JSON",
            ],
            label_visibility="collapsed",
        )

        uploaded_file = None
        if dataset_choice == "Upload CSV / JSON":
            uploaded_file = st.file_uploader(
                "Upload CSV, JSON, or JSONL",
                type=["csv", "json", "jsonl"],
                help="Any tabular CSV or JSON array of objects is supported; all columns are indexed.",
            )
            if uploaded_file is None:
                st.caption("Showing `faq.csv` until a file is uploaded.")

        if dataset_choice == "Courses Catalog (sample_courses.json)" and SAMPLE_COURSES_PATH.exists():
            raw_bytes = SAMPLE_COURSES_PATH.read_bytes()
            dataset_name = SAMPLE_COURSES_PATH.name
        elif uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            dataset_name = uploaded_file.name
        else:
            raw_bytes = DEFAULT_FAQ_PATH.read_bytes()
            dataset_name = DEFAULT_FAQ_PATH.name

        st.divider()
        st.subheader("2. Open-Weight LLM")
        provider = st.selectbox("Provider", list(PROVIDER_MODELS.keys()), index=0)

        api_key = ""
        base_url = "http://localhost:11434"
        if provider == "Groq":
            try:
                from dotenv import load_dotenv

                load_dotenv()
            except ImportError:
                pass
            env_key = os.getenv("GROQ_API_KEY", "").strip() or _safe_secret("GROQ_API_KEY")
            api_key = st.text_input(
                "Groq API Key",
                type="password",
                placeholder="gsk_... (or set GROQ_API_KEY)",
                help="Free API keys are available at https://console.groq.com.",
            )
            if not api_key and env_key:
                api_key = env_key
                st.caption("✅ Loaded `GROQ_API_KEY` from environment.")
        elif provider == "Hugging Face":
            env_hf = (
                os.getenv("HF_TOKEN", "").strip()
                or os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
                or _safe_secret("HF_TOKEN")
            )
            api_key = st.text_input(
                "Hugging Face Token",
                type="password",
                placeholder="hf_... (or set HF_TOKEN)",
            )
            if not api_key and env_hf:
                api_key = env_hf
                st.caption("✅ Loaded `HF_TOKEN` from environment.")
        elif provider == "Ollama":
            base_url = st.text_input("Ollama Base URL", value="http://localhost:11434", key="ollama_base_url")

        preset_models = list(PROVIDER_MODELS[provider])
        if provider == "Groq" and api_key:
            live_groq = get_cached_groq_models(api_key)
            if live_groq:
                # Keep recommended presets first when available, then append any additional account models.
                ordered = [m for m in preset_models if m in live_groq]
                extras = [m for m in live_groq if m not in ordered]
                preset_models = ordered + extras
        elif provider == "Ollama":
            detected = list_ollama_models(base_url, timeout=0.6)
            for m in detected:
                if m not in preset_models:
                    preset_models.insert(0, m)

        model_choice = st.selectbox("Model", [*preset_models, "Custom model ID…"])
        if model_choice == "Custom model ID…":
            model_name = st.text_input("Enter model ID", value=preset_models[0]).strip() or preset_models[0]
        else:
            model_name = model_choice

        llm_config = LLMConfig(
            provider=provider,
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0,
        )
        ready, status_note = _has_credentials(llm_config)
        if ready:
            st.success(f"LLM Status: {status_note}", icon="✅")
        else:
            st.warning(f"LLM Status: {status_note}", icon="⚠️")

        st.divider()
        st.subheader("3. Retrieval & Grounding")
        embed_model = st.selectbox("Embedding Model", EMBED_MODELS, index=0)
        top_k = st.slider("Top-k Retrieved Records", min_value=1, max_value=8, value=DEFAULT_TOP_K)
        min_score = st.slider(
            "Min Similarity Threshold",
            min_value=0.00,
            max_value=0.70,
            value=DEFAULT_MIN_SCORE,
            step=0.05,
            help="Queries whose top FAISS cosine similarity falls below this score are refused without calling the LLM.",
        )
        show_sources = st.toggle("Show source citations & scores", value=True)
        show_prompt_ctx = st.toggle("Show exact LLM context", value=False)

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑️ Clear Chat", width="stretch"):
                st.session_state.messages = []
                st.rerun()
        with col_b:
            history = st.session_state.get("messages", [])
            st.download_button(
                "💾 Export",
                data=_export_chat_markdown(history) if history else "No messages yet.",
                file_name="rag_chat_history.md",
                mime="text/markdown",
                disabled=not bool(history),
                width="stretch",
            )

    return {
        "raw_bytes": raw_bytes,
        "dataset_name": dataset_name,
        "embed_model": embed_model,
        "top_k": top_k,
        "min_score": min_score,
        "show_sources": show_sources,
        "show_prompt_ctx": show_prompt_ctx,
        "llm_config": llm_config,
        "llm_ready": ready,
    }


def _sample_prompts_for_dataset(dataset_name: str, df: pd.DataFrame) -> list[tuple[str, str]]:
    if dataset_name == "faq.csv":
        return [
            ("Factual", "What are the library timings?"),
            ("Paraphrase", "Can I get money off fees for good marks?"),
            ("In-Domain Refusal", "Does the college offer an MBA program?"),
            ("Off-Topic Refusal", "What is the capital of France?"),
        ]
    if dataset_name == "sample_courses.json":
        return [
            ("Factual", "Who teaches Natural Language Processing and LLMs?"),
            ("Paraphrase", "Which class covers SQL and B+ trees?"),
            ("In-Domain Refusal", "Who teaches Quantum Computing?"),
            ("Off-Topic Refusal", "What is the weather in Tokyo?"),
        ]
    prompts: list[tuple[str, str]] = []
    if "question" in df.columns and len(df) >= 1:
        prompts.append(("Sample Row 1", str(df.iloc[0]["question"])))
    if "question" in df.columns and len(df) >= 2:
        prompts.append(("Sample Row 2", str(df.iloc[1]["question"])))
    prompts.append(("Off-Topic Refusal", "What is the capital of France?"))
    return prompts


def _render_hits(hits: list[Any], min_score: float) -> None:
    if not hits:
        st.caption("No records matched.")
        return
    for hit in hits:
        badge = "Above gate" if hit.score >= min_score else "Below gate"
        with st.container():
            st.markdown(
                f'<div class="hit-card"><b>[{hit.rank}] Row {hit.chunk.row_index}</b> '
                f'· Cosine Similarity: <code>{hit.score:.3f}</code> ({badge})</div>',
                unsafe_allow_html=True,
            )
            st.progress(min(max(hit.score, 0.0), 1.0))
            meta_df = pd.DataFrame([hit.chunk.metadata])
            st.dataframe(meta_df, width="stretch", hide_index=True)


def _render_assistant_payload(
    msg: dict[str, Any],
    show_sources: bool,
    show_prompt_ctx: bool,
    min_score: float,
) -> None:
    status = msg.get("status", "grounded")
    if status == "grounded":
        st.markdown('<span class="badge-grounded">✓ Grounded in Dataset</span>', unsafe_allow_html=True)
    elif status == "refused":
        st.markdown('<span class="badge-refused">🛡 Refused — Not in Provided Dataset</span>', unsafe_allow_html=True)
    elif status == "error":
        st.markdown('<span class="badge-error">⚠ Provider Configuration Required</span>', unsafe_allow_html=True)

    st.write(msg["content"])

    meta = msg.get("meta")
    if meta:
        st.caption(meta)
    if msg.get("refusal_reason"):
        st.caption(f"Refusal reason: {msg['refusal_reason']}")

    hits = msg.get("hits") or []
    if show_sources and hits:
        with st.expander(f"🔍 Retrieved Source Records ({len(hits)}) & Similarity Scores"):
            _render_hits(hits, min_score=min_score)

    if show_prompt_ctx and msg.get("context_text"):
        with st.expander("📝 Exact Context Passed to LLM"):
            st.code(msg["context_text"], language="text")


def _process_question(
    question: str,
    rag: RAG,
    cfg: dict[str, Any],
) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating grounded answer…"):
            try:
                resp: RAGResponse = rag.answer(
                    question,
                    k=cfg["top_k"],
                    min_score=cfg["min_score"],
                    llm_config=cfg["llm_config"],
                )
                payload = {
                    "role": "assistant",
                    "content": resp.answer,
                    "status": "grounded" if resp.grounded else "refused",
                    "hits": resp.hits,
                    "context_text": resp.context_text,
                    "refusal_reason": resp.refusal_reason,
                    "meta": f"{resp.provider} · {resp.model} · {resp.latency_ms:.0f} ms",
                }
            except LLMConfigurationError as exc:
                hits = rag.retrieve(question, k=cfg["top_k"])
                payload = {
                    "role": "assistant",
                    "content": str(exc),
                    "status": "error",
                    "hits": hits,
                    "context_text": "",
                    "refusal_reason": None,
                    "meta": f"{cfg['llm_config'].provider} · Configuration required",
                }
            except Exception as exc:
                hits = rag.retrieve(question, k=cfg["top_k"])
                payload = {
                    "role": "assistant",
                    "content": f"LLM call failed: {exc}",
                    "status": "error",
                    "hits": hits,
                    "context_text": "",
                    "refusal_reason": None,
                    "meta": f"{cfg['llm_config'].provider} · Request error",
                }

        _render_assistant_payload(
            payload,
            show_sources=cfg["show_sources"],
            show_prompt_ctx=cfg["show_prompt_ctx"],
            min_score=cfg["min_score"],
        )
    st.session_state.messages.append(payload)


def _render_chat_tab(rag: RAG, stats: DatasetStats, cfg: dict[str, Any]) -> None:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Dataset", stats.source_name, f"{stats.clean_rows} clean rows")
    m2.metric("Vector Index", "FAISS Cosine", f"{len(rag.chunks)} chunks · {rag.embedding_dim}d")
    m3.metric("LLM Backend", cfg["llm_config"].provider, cfg["llm_config"].model)
    m4.metric("Grounding Gate", f"Top-{cfg['top_k']}", f"Min score {cfg['min_score']:.2f}")

    samples = _sample_prompts_for_dataset(stats.source_name, rag.df)
    st.caption("Quick test prompts:")
    sample_cols = st.columns(len(samples))
    queued_prompt: str | None = None
    for idx, (label, q_text) in enumerate(samples):
        with sample_cols[idx]:
            if st.button(f"{label}: {q_text}", key=f"sample_btn_{idx}", width="stretch"):
                queued_prompt = q_text

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages and not queued_prompt:
        if cfg["llm_ready"]:
            st.info(
                "Ask any question about the loaded dataset below, or click a quick test prompt above. "
                "Questions outside the dataset will be refused rather than answered from general knowledge."
            )
        else:
            st.info(
                "Ask a question below or try a quick test prompt. Out-of-dataset gating runs immediately; "
                "add a free Groq API key (or select Ollama / Hugging Face) in the sidebar for LLM answers."
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            else:
                _render_assistant_payload(
                    msg,
                    show_sources=cfg["show_sources"],
                    show_prompt_ctx=cfg["show_prompt_ctx"],
                    min_score=cfg["min_score"],
                )

    chat_prompt = st.chat_input("Ask a question strictly from the provided dataset…")
    active_question = chat_prompt or queued_prompt
    if active_question:
        _process_question(active_question, rag, cfg)


def _render_dataset_tab(rag: RAG, stats: DatasetStats) -> None:
    st.subheader("Dataset Cleaning & Indexing Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Raw Rows", stats.raw_rows)
    c2.metric("Missing Removed", stats.missing_removed)
    c3.metric("Duplicates Removed", stats.duplicates_removed)
    c4.metric("Clean Records", stats.clean_rows)
    c5.metric("FAISS Vectors", len(rag.chunks), f"{rag.embedding_dim} dims")

    st.subheader("Search & Inspect Clean Records")
    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        search_text = st.text_input("Filter rows containing text", placeholder="e.g. scholarship, library, 85000")
    with filter_col2:
        cat_col = next((c for c in ("category", "department") if c in rag.df.columns), None)
        selected_cat = "All"
        if cat_col:
            options = ["All"] + sorted(rag.df[cat_col].astype(str).unique().tolist())
            selected_cat = st.selectbox(f"Filter by {cat_col}", options)

    view_df = rag.df.copy()
    if cat_col and selected_cat != "All":
        view_df = view_df[view_df[cat_col].astype(str) == selected_cat]
    if search_text.strip():
        needle = search_text.strip().lower()
        mask = view_df.apply(lambda row: needle in " ".join(row.astype(str)).lower(), axis=1)
        view_df = view_df[mask]

    st.dataframe(view_df, width="stretch", hide_index=True)

    with st.expander("🧩 Indexed Search Chunks Preview"):
        chunk_df = pd.DataFrame(
            [
                {"Chunk ID": c.chunk_id, "Row #": c.row_index, "Words": len(c.text.split()), "Chunk Text": c.text}
                for c in rag.chunks
            ]
        )
        st.dataframe(chunk_df, width="stretch", hide_index=True)

    with st.expander("🏗️ RAG Pipeline Architecture & Grounding Prompt"):
        st.markdown(
            "**Pipeline Flow:** `User Question` → `SentenceTransformer` (`"
            + rag.embed_model_name
            + "`) → `FAISS IndexFlatIP (Cosine)` → `Top-k Records` → `Grounded LLM Prompt` → `Streamlit UI`"
        )
        st.code(SYSTEM_PROMPT, language="text")


def _render_evaluation_tab(rag: RAG, stats: DatasetStats, cfg: dict[str, Any]) -> None:
    st.subheader("Retrieval Accuracy & Groundedness Evaluation")
    if stats.source_name != "faq.csv":
        st.warning(
            "The default 14-question benchmark targets `faq.csv`. Switch to `College FAQ (faq.csv)` in the sidebar "
            "to evaluate on the standard College FAQ benchmark, or test custom questions in the Chat tab."
        )

    col_ret, col_e2e = st.columns(2)

    with col_ret:
        st.markdown("#### 1. Retrieval & Threshold Benchmark (Offline)")
        st.caption("Evaluates FAISS top-k recall and similarity separation without calling an LLM.")
        if st.button("▶ Run Retrieval Benchmark", width="stretch"):
            ret_df, ret_summary = evaluate_retrieval(
                rag,
                cases=DEFAULT_FAQ_TESTS,
                k=cfg["top_k"],
                min_score=cfg["min_score"],
            )
            st.session_state["ret_eval"] = (ret_df, ret_summary)

    with col_e2e:
        st.markdown("#### 2. Full End-to-End LLM Benchmark")
        st.caption(f"Runs all {len(DEFAULT_FAQ_TESTS)} test cases through {cfg['llm_config'].provider} ({cfg['llm_config'].model}).")
        if st.button("🚀 Run Full LLM Benchmark", type="primary", width="stretch"):
            if not cfg["llm_ready"]:
                st.error("Configure a valid Groq API key, Hugging Face token, or running Ollama server in the sidebar first.")
            else:
                with st.spinner(f"Running {len(DEFAULT_FAQ_TESTS)} test cases on {cfg['llm_config'].model}…"):
                    try:
                        e2e_df, e2e_summary = evaluate_end_to_end(
                            rag,
                            llm_config=cfg["llm_config"],
                            cases=DEFAULT_FAQ_TESTS,
                            k=cfg["top_k"],
                            min_score=cfg["min_score"],
                        )
                        st.session_state["e2e_eval"] = (e2e_df, e2e_summary)
                        history = st.session_state.setdefault("e2e_runs", [])
                        history = [r for r in history if not (r["Provider"] == e2e_summary["provider"] and r["Model"] == e2e_summary["model"])]
                        history.append(
                            {
                                "Provider": e2e_summary["provider"],
                                "Model": e2e_summary["model"],
                                "Overall Accuracy": round(e2e_summary["overall_accuracy"] * 100, 1),
                                "In-Dataset Accuracy": round(e2e_summary["in_dataset_accuracy"] * 100, 1),
                                "Refusal Rate": round(e2e_summary["refusal_accuracy"] * 100, 1),
                                "Avg Latency (ms)": round(e2e_summary["avg_latency_ms"], 1),
                            }
                        )
                        st.session_state["e2e_runs"] = history
                    except Exception as exc:
                        st.error(f"End-to-end benchmark failed: {exc}")

    if "ret_eval" in st.session_state:
        ret_df, ret_summary = st.session_state["ret_eval"]
        st.divider()
        st.markdown("##### Retrieval Benchmark Results")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Recall@k (In-Dataset)", f"{ret_summary['recall_at_k']:.0%}")
        r2.metric("In-Dataset Gate Pass", f"{ret_summary['in_dataset_gate_pass_rate']:.0%}")
        r3.metric("Layer-1 Out-of-Dataset Block", f"{ret_summary['layer1_refusal_rate']:.0%}")
        r4.metric(
            "Mean Score (In vs Out)",
            f"{ret_summary['mean_in_score']:.2f}",
            f"Out: {ret_summary['mean_out_score']:.2f}",
        )

        bars = (
            alt.Chart(ret_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Top-1 Score:Q", scale=alt.Scale(domain=[0, 1]), title="Cosine Similarity Score"),
                y=alt.Y("Question:N", sort="-x", title=None),
                color=alt.Color(
                    "Category:N",
                    scale=alt.Scale(
                        domain=["factual", "paraphrase", "out-of-dataset"],
                        range=["#10b981", "#3b82f6", "#f59e0b"],
                    ),
                ),
                tooltip=["Category", "Question", "Top-1 Score", "Retrieval Status"],
            )
            .properties(height=360)
        )
        threshold_rule = (
            alt.Chart(pd.DataFrame({"threshold": [cfg["min_score"]]}))
            .mark_rule(color="#ef4444", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="threshold:Q")
        )
        st.altair_chart(bars + threshold_rule, width="stretch")
        st.dataframe(ret_df, width="stretch", hide_index=True)

        st.download_button(
            "⬇ Download Retrieval Report (.md)",
            data=render_markdown_report(ret_df, ret_summary, mode="Retrieval & Threshold Benchmark"),
            file_name="retrieval_report.md",
            mime="text/markdown",
        )

    if "e2e_eval" in st.session_state:
        e2e_df, e2e_summary = st.session_state["e2e_eval"]
        st.divider()
        st.markdown(f"##### End-to-End LLM Benchmark ({e2e_summary['provider']} · {e2e_summary['model']})")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Overall Grounded Accuracy", f"{e2e_summary['overall_accuracy']:.0%}")
        e2.metric("In-Dataset Answer Accuracy", f"{e2e_summary['in_dataset_accuracy']:.0%}")
        e3.metric("Out-of-Dataset Refusal Rate", f"{e2e_summary['refusal_accuracy']:.0%}")
        e4.metric("Avg Latency", f"{e2e_summary['avg_latency_ms']:.0f} ms")

        st.dataframe(e2e_df, width="stretch", hide_index=True)
        if len(st.session_state.get("e2e_runs", [])) > 1:
            st.markdown("##### Model Comparison Across Runs")
            st.dataframe(pd.DataFrame(st.session_state["e2e_runs"]), width="stretch", hide_index=True)
        st.download_button(
            "⬇ Download Full Test Report (test_report.md)",
            data=render_markdown_report(e2e_df, e2e_summary, mode="End-to-End RAG Evaluation"),
            file_name="test_report.md",
            mime="text/markdown",
        )


def main() -> None:
    _inject_custom_css()
    st.markdown(
        """
        <div class="hero-box">
            <p class="hero-title">🎓 Grounded Dataset RAG Chatbot</p>
            <p class="hero-sub">
                Strict Retrieval-Augmented Generation using SentenceTransformers, FAISS, and open-weight LLMs (Groq · Ollama · Hugging Face).
                Answers strictly from retrieved records and refuses unsupported questions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cfg = _render_sidebar()

    try:
        rag, stats = build_cached_rag(
            raw_bytes=cfg["raw_bytes"],
            filename=cfg["dataset_name"],
            embed_model=cfg["embed_model"],
        )
    except Exception as exc:
        st.error(f"Failed to load or index dataset '{cfg['dataset_name']}': {exc}")
        st.stop()

    tab_chat, tab_data, tab_eval = st.tabs(
        ["💬 Chatbot", "📚 Dataset & Vector Index", "🧪 Evaluation & Test Report"]
    )
    with tab_chat:
        _render_chat_tab(rag, stats, cfg)
    with tab_data:
        _render_dataset_tab(rag, stats)
    with tab_eval:
        _render_evaluation_tab(rag, stats, cfg)


if __name__ == "__main__":
    main()
