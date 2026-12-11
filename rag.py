"""Core RAG pipeline: load & clean -> chunk -> embed -> FAISS index -> retrieve -> grounded generation."""
from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

REFUSAL = "I could not find this information in the provided dataset."
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_MODELS = [
    "all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "all-mpnet-base-v2",
]
DEFAULT_MIN_SCORE = 0.30
DEFAULT_TOP_K = 3

PROVIDER_MODELS: dict[str, list[str]] = {
    "Groq": [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "allam-2-7b",
    ],
    "Ollama": [
        "llama3.2",
        "qwen2.5:7b",
        "mistral",
        "gemma2:9b",
    ],
    "Hugging Face": [
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
        "mistralai/Mistral-7B-Instruct-v0.3",
    ],
}

SYSTEM_PROMPT = (
    "Answer using only the retrieved context. If the context does not contain "
    f'the answer, say: "{REFUSAL}" Do not invent facts.\n'
    "When the context supports an answer, respond clearly and concisely, and cite "
    "the supporting source numbers like [1] or [1][2]. Never use outside or general knowledge."
)


class LLMConfigurationError(RuntimeError):
    """Raised when the selected LLM provider is missing credentials or unreachable."""


@dataclass(frozen=True)
class DatasetStats:
    """Summary metrics produced during dataset loading and cleaning."""

    source_name: str
    raw_rows: int
    missing_removed: int
    duplicates_removed: int
    clean_rows: int
    columns: list[str]


@dataclass(frozen=True)
class DocumentChunk:
    """A single searchable document chunk derived from a dataset row."""

    chunk_id: str
    row_index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalHit:
    """One retrieved chunk and its cosine similarity score."""

    rank: int
    score: float
    chunk: DocumentChunk


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for the selected open/open-weight LLM backend."""

    provider: str = "Groq"
    model: str = "openai/gpt-oss-20b"
    api_key: str | None = None
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 1024


@dataclass(frozen=True)
class RAGResponse:
    """Structured output returned by a full RAG query."""

    question: str
    answer: str
    hits: list[RetrievalHit]
    context_text: str
    grounded: bool
    refusal_reason: str | None
    provider: str
    model: str
    latency_ms: float


def _read_bytes_and_name(source: str | Path | BinaryIO, filename: str | None = None) -> tuple[bytes, str]:
    """Read raw bytes and resolve a lowercase extension-bearing filename."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return path.read_bytes(), filename or path.name
    raw_name = filename or getattr(source, "name", "uploaded.csv")
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    if isinstance(data, str):
        data = data.encode("utf-8")
    return data, raw_name


def _decode_text(raw_bytes: bytes) -> str:
    """Decode bytes using UTF-8 (with BOM handling) and fall back to Latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode dataset file as UTF-8 or Latin-1.")


def _parse_json_records(text: str) -> pd.DataFrame:
    """Parse standard JSON arrays, wrapped record dicts, or JSON Lines into a DataFrame."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("JSON dataset is empty.")

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return pd.read_json(io.StringIO(stripped), lines=True)

    if isinstance(parsed, list):
        return pd.DataFrame(parsed)
    if isinstance(parsed, dict):
        for key in ("records", "data", "items", "rows", "faqs", "questions"):
            if isinstance(parsed.get(key), list):
                return pd.DataFrame(parsed[key])
        for value in parsed.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return pd.DataFrame(value)
        return pd.DataFrame([parsed])
    raise ValueError("Unsupported JSON structure: expected a list of objects or records.")


def load_dataset_with_stats(
    source: str | Path | BinaryIO,
    filename: str | None = None,
) -> tuple[pd.DataFrame, DatasetStats]:
    """Load CSV/JSON/JSONL data, clean whitespace/missing/duplicate rows, and return cleaning metrics."""
    raw_bytes, resolved_name = _read_bytes_and_name(source, filename)
    ext = Path(resolved_name).suffix.lower()
    text = _decode_text(raw_bytes)

    if ext in (".json", ".jsonl", ".ndjson"):
        df = _parse_json_records(text) if ext == ".json" else pd.read_json(io.StringIO(text), lines=True)
    elif ext == ".csv":
        df = pd.read_csv(io.StringIO(text))
    else:
        raise ValueError(f"Unsupported dataset format '{ext}'. Please provide a .csv, .json, or .jsonl file.")

    if df.empty or len(df.columns) == 0:
        raise ValueError("The uploaded dataset contains no rows or columns.")

    raw_rows = len(df)

    # Clean column names and strip whitespace from string cells; blank cells become NA.
    df.columns = [str(col).strip() for col in df.columns]
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].map(
                lambda v: v.strip() if isinstance(v, str) else v
            )
            df[col] = df[col].replace(r"^\s*$", pd.NA, regex=True)

    # Drop records with missing values, then remove duplicate rows.
    df_non_null = df.dropna(how="any")
    missing_removed = raw_rows - len(df_non_null)

    df_clean = df_non_null.drop_duplicates().reset_index(drop=True)
    duplicates_removed = len(df_non_null) - len(df_clean)

    if df_clean.empty:
        raise ValueError("No valid records remain after removing missing and duplicate rows.")

    stats = DatasetStats(
        source_name=resolved_name,
        raw_rows=raw_rows,
        missing_removed=missing_removed,
        duplicates_removed=duplicates_removed,
        clean_rows=len(df_clean),
        columns=list(df_clean.columns),
    )
    return df_clean, stats


def load_dataset(path: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Convenience loader returning only the cleaned DataFrame."""
    df, _ = load_dataset_with_stats(path, filename=filename)
    return df


def prepare_documents(
    df: pd.DataFrame,
    max_words: int = 180,
    overlap_words: int = 30,
) -> list[DocumentChunk]:
    """Convert each cleaned row into one or more searchable text chunks with row metadata."""
    chunks: list[DocumentChunk] = []
    columns = list(df.columns)

    for idx, row in df.iterrows():
        row_index = int(idx) + 1
        metadata = {str(col): row[col] for col in columns}
        full_text = " | ".join(f"{col}: {row[col]}" for col in columns)
        words = full_text.split()

        if len(words) <= max_words:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"row_{row_index}_c1",
                    row_index=row_index,
                    text=full_text,
                    metadata=metadata,
                )
            )
            continue

        # Split long rows into overlapping windows while preserving the leading field as context.
        step = max(1, max_words - overlap_words)
        prefix = f"{columns[0]}: {row[columns[0]]} | " if columns else ""
        part = 1
        for start in range(0, len(words), step):
            window = " ".join(words[start : start + max_words])
            chunk_text = window if start == 0 else f"{prefix}{window}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"row_{row_index}_c{part}",
                    row_index=row_index,
                    text=chunk_text,
                    metadata=metadata,
                )
            )
            if start + max_words >= len(words):
                break
            part += 1

    return chunks


def make_documents(df: pd.DataFrame) -> list[str]:
    """Return plain searchable text strings for each dataset record."""
    return [chunk.text for chunk in prepare_documents(df)]


def load_embedder(model_name: str = DEFAULT_EMBED_MODEL) -> SentenceTransformer:
    """Load a SentenceTransformer model, falling back to local cache if offline."""
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        # Offline fallback for cached Hugging Face models (such as all-MiniLM-L6-v2).
        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            raise RuntimeError(
                f"Could not load embedding model '{model_name}'. "
                "Ensure internet access for first download or use a locally cached model."
            ) from exc


def resolve_api_key(provider: str, explicit_key: str | None = None) -> str:
    """Resolve provider API credentials from explicit UI input or environment variables."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if provider == "Groq":
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise LLMConfigurationError(
                "Missing GROQ_API_KEY. Enter your Groq API key in the sidebar or set the GROQ_API_KEY environment variable."
            )
        return key
    if provider == "Hugging Face":
        key = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
        if not key:
            raise LLMConfigurationError(
                "Missing HF_TOKEN. Enter your Hugging Face access token in the sidebar or set HF_TOKEN."
            )
        return key
    return ""


def list_ollama_models(base_url: str = "http://localhost:11434", timeout: float = 1.5) -> list[str]:
    """Query a local Ollama server for installed model tags; return [] if unreachable."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in payload.get("models", []) if isinstance(m, dict) and m.get("name")]
    except Exception:
        return []


def list_groq_models(api_key: str | None = None) -> list[str]:
    """Query Groq for active chat-capable models; return [] if key missing or offline."""
    try:
        from groq import Groq

        resolved = resolve_api_key("Groq", api_key)
        models = Groq(api_key=resolved, timeout=3.0).models.list().data
        excluded = ("whisper", "orpheus", "guard", "tts", "playai")
        chat_ids = [
            m.id
            for m in models
            if getattr(m, "id", "") and not any(tag in m.id.lower() for tag in excluded)
        ]
        return sorted(chat_ids)
    except Exception:
        return []


def _call_groq(messages: list[dict[str, str]], config: LLMConfig) -> str:
    from groq import Groq

    api_key = resolve_api_key("Groq", config.api_key)
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        messages=messages,
    )
    content = resp.choices[0].message.content
    return (content or "").strip()


def _call_ollama(messages: list[dict[str, str]], config: LLMConfig) -> str:
    url = f"{config.base_url.rstrip('/')}/api/chat"
    body = json.dumps(
        {
            "model": config.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": config.temperature},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise LLMConfigurationError(
            f"Could not reach Ollama at {config.base_url}. Ensure Ollama is running ('ollama serve') "
            f"and model '{config.model}' is pulled."
        ) from exc
    return str(payload.get("message", {}).get("content", "")).strip()


def _call_huggingface(messages: list[dict[str, str]], config: LLMConfig) -> str:
    from huggingface_hub import InferenceClient

    token = resolve_api_key("Hugging Face", config.api_key)
    client = InferenceClient(token=token)
    temp = config.temperature if config.temperature > 0 else 0.01
    resp = client.chat_completion(
        model=config.model,
        messages=messages,
        temperature=temp,
        max_tokens=config.max_tokens,
    )
    content = resp.choices[0].message.content
    return (content or "").strip()


def generate_with_llm(messages: list[dict[str, str]], config: LLMConfig) -> str:
    """Dispatch chat completion to the configured open-weight LLM provider."""
    if config.provider == "Groq":
        return _call_groq(messages, config)
    if config.provider == "Ollama":
        return _call_ollama(messages, config)
    if config.provider == "Hugging Face":
        return _call_huggingface(messages, config)
    raise ValueError(f"Unsupported LLM provider: {config.provider}")


def format_context(hits: list[RetrievalHit]) -> str:
    """Format retrieved chunks into numbered context blocks for LLM grounding."""
    blocks = []
    for hit in hits:
        blocks.append(
            f"[{hit.rank}] (Row {hit.chunk.row_index} | Similarity: {hit.score:.3f})\n{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def _clean_llm_typography(text: str) -> str:
    """Normalize non-breaking spaces/hyphens and full-width citation brackets like 【1】 -> [1]."""
    cleaned = text.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2011", "-")
    cleaned = re.sub(r"【(\d+)】", r"[\1]", cleaned)
    return cleaned.strip()


def is_refusal_response(text: str) -> bool:
    """Detect whether an LLM response refused the question as unsupported by context."""
    lowered = text.lower().strip()
    refusal_markers = (
        "could not find this information in the provided dataset",
        "not available in the provided dataset",
        "not mentioned in the provided dataset",
        "does not contain this information",
        "context does not contain",
    )
    return any(marker in lowered for marker in refusal_markers)


class RAG:
    """End-to-end Retrieval-Augmented Generation engine backed by SentenceTransformers + FAISS."""

    def __init__(
        self,
        df: pd.DataFrame,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embedder: SentenceTransformer | None = None,
        max_words: int = 180,
        overlap_words: int = 30,
    ):
        if df.empty:
            raise ValueError("Cannot build a RAG index from an empty DataFrame.")
        self.df = df.reset_index(drop=True)
        self.embed_model_name = embed_model
        self.embedder = embedder if embedder is not None else load_embedder(embed_model)
        self.chunks = prepare_documents(self.df, max_words=max_words, overlap_words=overlap_words)
        self.docs = [c.text for c in self.chunks]

        vecs = self.embedder.encode(self.docs, normalize_embeddings=True, show_progress_bar=False)
        vecs_f32 = np.ascontiguousarray(vecs, dtype="float32")
        self.embedding_dim = int(vecs_f32.shape[1])
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(vecs_f32)

    def retrieve(self, question: str, k: int = DEFAULT_TOP_K) -> list[RetrievalHit]:
        """Return the top-k dataset chunks ranked by cosine similarity."""
        cleaned = question.strip()
        if not cleaned or not self.chunks:
            return []
        top_k = max(1, min(int(k), len(self.chunks)))
        q_vec = self.embedder.encode([cleaned], normalize_embeddings=True, show_progress_bar=False)
        scores, ids = self.index.search(np.ascontiguousarray(q_vec, dtype="float32"), top_k)

        hits: list[RetrievalHit] = []
        for rank, (idx, raw_score) in enumerate(zip(ids[0], scores[0]), start=1):
            if idx == -1:
                continue
            clipped_score = float(max(0.0, min(1.0, raw_score)))
            hits.append(RetrievalHit(rank=rank, score=clipped_score, chunk=self.chunks[int(idx)]))
        return hits

    def answer(
        self,
        question: str,
        k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
        llm_config: LLMConfig | None = None,
    ) -> RAGResponse:
        """Retrieve relevant records and generate a strictly dataset-grounded response."""
        started = time.perf_counter()
        config = llm_config or LLMConfig()
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")

        hits = self.retrieve(cleaned_q, k=k)
        if not hits or hits[0].score < min_score:
            elapsed = (time.perf_counter() - started) * 1000
            top_score = hits[0].score if hits else 0.0
            return RAGResponse(
                question=cleaned_q,
                answer=REFUSAL,
                hits=hits,
                context_text="",
                grounded=False,
                refusal_reason=f"Top similarity ({top_score:.3f}) < threshold ({min_score:.2f}).",
                provider="Retrieval Gate",
                model="FAISS Threshold",
                latency_ms=elapsed,
            )

        # Keep top hit plus any remaining hits above a low relevance floor to avoid noise.
        floor = max(0.15, min_score * 0.5)
        context_hits = [hits[0]] + [h for h in hits[1:] if h.score >= floor]
        context_text = format_context(context_hits)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {cleaned_q}"},
        ]
        raw_reply = _clean_llm_typography(generate_with_llm(messages, config))
        elapsed = (time.perf_counter() - started) * 1000

        if not raw_reply or is_refusal_response(raw_reply):
            return RAGResponse(
                question=cleaned_q,
                answer=REFUSAL,
                hits=hits,
                context_text=context_text,
                grounded=False,
                refusal_reason="LLM verified the retrieved context does not answer the question.",
                provider=config.provider,
                model=config.model,
                latency_ms=elapsed,
            )

        return RAGResponse(
            question=cleaned_q,
            answer=raw_reply,
            hits=hits,
            context_text=context_text,
            grounded=True,
            refusal_reason=None,
            provider=config.provider,
            model=config.model,
            latency_ms=elapsed,
        )
