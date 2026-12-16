# Resume vs. Job Description Matcher

An end-to-end Streamlit + modular Python backend application that ingests candidate resumes (PDF, TXT, MD) and pasted Job Descriptions, persists extracted text inputs inside the root `saved_inputs/` folder, scores the match transparently, and generates exact skill gaps, 3 tailored screening questions, and a 5-line recruiter-ready summary.

Runs **100% out of the box with zero API keys** (and optionally supports free-tier Gemini or Groq keys for LLM-enhanced question phrasing).

---

## Project Architecture

- `frontend.py` — Pure Streamlit UI (`Upload Resume`, `Paste Job Description`, `🔍 Search`, KPI verdict header, 5-line summary + downloads, Matched vs. Missing skill evidence cards, 3 tailored screening questions, scoring transparency breakdown, and saved file inspector).
- `backend/` — Modular backend services:
  - `schemas.py` — Pydantic data models for documents, skill evidence, score components, screening questions, and reports.
  - `parser.py` — Dual-engine PDF/text ingestion (`pypdf` + `pdfplumber` fallback) with graceful error diagnostics for empty, scanned/image-only, encrypted, binary, and corrupted files.
  - `storage.py` — Saves extracted `resume.txt`, `jd.txt`, and `report.json` under `saved_inputs/latest/` and `saved_inputs/runs/<timestamp>_<slug>/` inside the project root, then reads saved context back for scoring.
  - `skills.py` — Canonical skill taxonomy + alias normalization (`k8s` → `Kubernetes`, `postgres` → `PostgreSQL`, etc.), Required vs. Preferred JD section parsing, boundary-safe matching (avoids false positives like matching `Go` inside `Google`), and resume evidence snippet extraction.
  - `matcher.py` — Transparent weighted scoring engine:
    - **55%** Weighted Skill Coverage (Required `2x`, Preferred `1x`)
    - **25%** Content & Domain Similarity (`scikit-learn` TF-IDF bigram cosine similarity)
    - **20%** Experience & Project Claim Depth (years extraction + quantified bullet detection)
    - Plus a **missing-core-skills guardrail** that caps inflated scores if `< 35%` of required skills are present.
  - `questions.py` — Deterministic local generator for 3 targeted screening questions (missing required/preferred skills + verbatim resume project claim probes).
  - `llm_client.py` — Optional free-tier Gemini (`gemini-2.5-flash`) / Groq (`llama-3.1-8b-instant`) question enhancer with automatic fallback to `questions.py` on missing key, network error, or invalid JSON.
  - `exporter.py` — Crisp 5-line recruiter summary + `.txt`, `.md`, and `.json` export formatters.
  - `service.py` — End-to-end orchestrator (`ingest → save to root folder → read saved context → score → generate questions & summary → persist JSON`).
- `test_data/` — Self-created realistic JDs, PDF/TXT resumes, and edge-case files (`edge_empty.pdf`, `edge_scanned_image_only.pdf`, `edge_corrupted.pdf`, `edge_empty.txt`).
- `tests/test_matcher.py` — Automated pytest suite covering real PDFs, edge cases, scoring order, persistence, and fallback behavior.

---

## Quick Start

```bash
pip install -r requirements.txt
python -m streamlit run frontend.py
```

Run tests:

```bash
python -m pytest -v
```

---

## Short Write-Up (Problem Breakdown, Edge Cases, Next Steps)

### 1. How I Broke Down the Problem
- **Decoupled Frontend & Backend**: `frontend.py` handles strictly presentation and user workflow, while `backend/` cleanly separates ingestion (`parser.py`), persistence (`storage.py`), skill intelligence (`skills.py`), scoring (`matcher.py`), question generation (`questions.py` + `llm_client.py`), and exports (`exporter.py`).
- **Context Grounding**: Clicking **Search** first extracts and writes `resume.txt` and `jd.txt` into `saved_inputs/` at the project root, then scores directly from the saved text artifacts for auditability.
- **Anti-Hallucination & Transparency**: Instead of opaque LLM-only scores, every matched skill displays the exact line from the resume where it appeared, every gap shows the JD requirement line, and every score displays the exact sub-score formula and weights.

### 2. Edge Cases Tested
- **Empty 0-byte PDF & whitespace-only TXT** (`edge_empty.pdf`, `edge_empty.txt`) → cleanly rejected with actionable diagnostic message.
- **Image-only / scanned PDF** (`edge_scanned_image_only.pdf`) → detects `page_count > 0` with `0` extractable words across both `pypdf` and `pdfplumber` and flags as a scanned PDF instead of silently returning a 0% match.
- **Corrupted / malformed PDF & binary garbage** (`edge_corrupted.pdf`) → caught cleanly with structured error status.
- **Short-token false positives** → strict boundary matching prevents `Go` matching `Google` or `R` matching `React`.
- **LLM failure / missing API key** → runs out of the box in `Local NLP & Skill Engine (No-Key Mode)` and falls back cleanly if an optional key fails.

### 3. What I'd Build Next
- Optional local OCR fallback (e.g., `pytesseract` / `rapidocr-onnxruntime`) for scanned PDFs when an image-only resume is detected.
- Batch ranking view to upload 10–20 resumes against one JD and export a ranked shortlist CSV.
- Custom recruiter skill weight overrides (marking specific JD skills as "non-negotiable").
