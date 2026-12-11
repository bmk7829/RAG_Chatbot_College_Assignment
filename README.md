# Grounded Dataset RAG Chatbot (Streamlit)

A Retrieval-Augmented Generation (RAG) chatbot that answers user questions **strictly from a supplied CSV or JSON dataset**. When an answer is not present in the dataset, the chatbot refuses with:

> `I could not find this information in the provided dataset.`

---

## Architecture

```
User Question
   │
   ▼
Embedding Model (SentenceTransformers: all-MiniLM-L6-v2)
   │
   ▼
Vector Database (FAISS IndexFlatIP with L2-normalized cosine similarity)
   │
   ▼
Top-k Relevant Dataset Records  ──(Top-1 < MIN_SCORE)──▶ Immediate Refusal
   │
   ▼ (Top-1 >= MIN_SCORE)
Strict Grounding Prompt + Retrieved Context + Question
   │
   ▼
Open-Weight LLM (Groq / Ollama / Hugging Face, temperature = 0.0)
   │
   ▼
Grounded Answer with Citations [1][2] (or Refusal) ──▶ Streamlit UI
```

### Two-Layer Anti-Hallucination Design
1. **Retrieval Similarity Gate (`MIN_SCORE`):** If no retrieved record meets the cosine similarity threshold (default `0.30`), the pipeline refuses immediately without invoking the LLM.
2. **Strict Grounding System Prompt:** Sends **only** the retrieved context and user question to the LLM with `temperature=0.0` and the mandated instruction:
   > *Answer using only the retrieved context. If the context does not contain the answer, say: "I could not find this information in the provided dataset." Do not invent facts.*

---

## Project Structure

| File | Purpose |
|---|---|
| `faq.csv` | Primary College FAQ dataset (25 cleaned records across 10 categories) |
| `sample_courses.json` | Secondary sample JSON dataset (8 university courses) to test JSON loading |
| `rag.py` | Core RAG pipeline: CSV/JSON cleaning, chunking, SentenceTransformer embeddings, FAISS indexing, multi-provider LLM client |
| `eval_suite.py` | 14-question benchmark suite (factual, paraphrased, out-of-dataset) + retrieval & end-to-end metrics |
| `app.py` | Multi-tab Streamlit UI (Chat Assistant, Dataset & Index Explorer, Evaluation & Test Report) |
| `test_report.py` | CLI runner to generate `test_report.md` |
| `test_rag_pipeline.py` | Automated unit & integration tests for cleaning, chunking, FAISS retrieval, grounding, and UI |
| `requirements.txt` | Python dependencies |
| `.env.example` | Environment variable template for `GROQ_API_KEY` / `HF_TOKEN` |

---

## Setup & Run Instructions

### 1. Create / Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(macOS/Linux: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

### 2. Configure an Open-Weight LLM Provider
Choose any of the three supported providers:

- **Option A — Groq (Recommended, fast cloud inference):**
  Get a free API key at <https://console.groq.com>, then either:
  - Copy `.env.example` to `.env` and set `GROQ_API_KEY=gsk_...`, **or**
  - Run `set GROQ_API_KEY=gsk_...` (PowerShell: `$env:GROQ_API_KEY="gsk_..."`), **or**
  - Paste your key directly into the Streamlit sidebar under **Open-Weight LLM**.
  - Supported catalog models include `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, and `allam-2-7b` (plus live model discovery from Groq).

- **Option B — Ollama (100% Local):**
  Install Ollama (<https://ollama.com>), pull a model (e.g. `ollama pull llama3.2`), ensure `ollama serve` is running, and select **Ollama** in the sidebar.

- **Option C — Hugging Face Inference API:**
  Set `HF_TOKEN` in `.env` or paste it in the sidebar, and select **Hugging Face**.

### 3. Launch the Streamlit App
```powershell
streamlit run app.py
```

### 4. Run Tests & Generate the Evaluation Report
```powershell
# Automated unit & integration tests (runs offline)
python -m unittest test_rag_pipeline.py -v

# Offline FAISS retrieval & similarity threshold benchmark
python test_report.py --retrieval-only --output retrieval_report.md

# Full end-to-end evaluation with live LLM (requires GROQ_API_KEY / HF_TOKEN / Ollama)
python test_report.py --provider Groq --model openai/gpt-oss-20b --output test_report.md
```

---

## Implemented Bonus Features
- Retrieved source row cards with cosine similarity progress bars and `[1]`/`[2]` citations
- Persistent conversation history with Markdown export
- Upload-your-own-dataset support (`.csv`, `.json`, `.jsonl`) with automatic cleaning stats
- Multi-provider open-weight LLM support (Groq Llama / GPT-OSS, Ollama local models, Hugging Face Inference)
- Interactive **Evaluation & Test Report** tab with Altair similarity threshold chart and downloadable Markdown reports
