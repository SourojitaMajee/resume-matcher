# Resume vs. Job Description Matcher

An end-to-end Streamlit + modular Python backend application that ingests candidate resumes (PDF, TXT, MD) and pasted Job Descriptions, persists extracted text inputs inside the root `saved_inputs/` folder, scores the match transparently, and generates exact skill gaps, 3 tailored screening questions, and a 5-line recruiter-ready summary.

Runs **100% out of the box with zero API keys** (and optionally supports free-tier Gemini or Groq keys—via the sidebar or `.env`—for full end-to-end LLM evaluation with automatic fallback).

## Demo Video
- 🎥 **[Watch the Demo Walkthrough](https://drive.google.com/file/d/1cxmuloNONODE07s1GEttzFeroPTfWH1N/view?usp=sharing)**

---

## Project Architecture

- `frontend.py` — Pure Streamlit UI (`Upload Resume`, `Paste Job Description`, `🔍 Search`, KPI verdict header, 5-line summary + downloads, Matched vs. Missing skill evidence cards, 3 tailored screening questions, scoring transparency breakdown, and saved file inspector).
- `backend/` — Modular backend services:
  - `schemas.py` — Pydantic data models for documents, skill evidence, score components, screening questions, and reports.
  - `parser.py` — Dual-engine PDF/text ingestion (`pypdf` + `pdfplumber` fallback) with graceful error diagnostics for empty, scanned/image-only, encrypted, binary, and corrupted files.
  - `storage.py` — Saves extracted `resume.txt`, `jd.txt`, and `report.json` under `saved_inputs/latest/` and `saved_inputs/runs/<timestamp>_<slug>/` inside the project root (storing relative paths to avoid exposing local machine directories), then reads saved context back for scoring.
  - `skills.py` — Dynamic JD requirement extraction (`Required` vs. `Preferred` sections) + wrapped PDF line merging, aligned against resume lines via `FeatureUnion` (`word (1,2)` + `char_wb (3,5)` TF-IDF cosine similarity) across any domain (tech and non-tech) and morphological variants (`recordkeeping` ≈ `records`, `containerized` ≈ `containers`).
  - `matcher.py` — Transparent weighted scoring engine:
    - **55%** Weighted Skill Coverage (Required `2x`, Preferred `1x`)
    - **25%** Content & Domain Similarity (`scikit-learn` `FeatureUnion` of word `(1,2)` + `char_wb (3,5)` TF-IDF cosine similarity)
    - **20%** Experience & Project Claim Depth (tenure estimation excluding education ranges + JD-cosine-ranked quantified claims)
    - Plus a **missing-core-skills guardrail** that caps inflated scores if `< 35%` of required skills are present.
  - `questions.py` — Deterministic local generator for 3 targeted screening questions (missing required/preferred requirements + unquoted JD-aligned project claim probes).
  - `llm_client.py` — Optional free-tier Gemini (`gemini-3.8-flash`) / Groq (`openai/gpt-oss-120b`) end-to-end evaluator (loading keys from sidebar, env, or `.env` via `python-dotenv`), with Gemini → Groq → local deterministic engine fallback on missing key, network error, or invalid JSON.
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

*(Optional)* Add `GEMINI_API_KEY` or `GROQ_API_KEY` to a `.env` file in the project root (or enter them in the sidebar) to enable end-to-end LLM evaluation.

Run tests:

```bash
python -m pytest -v
```

---

## Short Write-Up (Problem Breakdown & Edge Cases)

### 1. How I Broke Down the Problem
- **Decoupled Frontend & Backend**: `frontend.py` handles strictly presentation and user workflow, while `backend/` cleanly separates ingestion (`parser.py`), persistence (`storage.py`), skill intelligence (`skills.py`), scoring (`matcher.py`), question generation (`questions.py` + `llm_client.py`), and exports (`exporter.py`).
- **Context Grounding**: Clicking **Search** first extracts and writes `resume.txt` and `jd.txt` into `saved_inputs/` at the project root, then scores directly from the saved text artifacts for auditability.
- **Anti-Hallucination & Transparency**: Instead of opaque LLM-only scores, every matched skill displays the exact line from the resume where it appeared, every gap shows the JD requirement line, and every score displays the exact sub-score formula and weights.

### 2. Edge Cases Tested
- **Empty 0-byte PDF & whitespace-only TXT** (`edge_empty.pdf`, `edge_empty.txt`) → cleanly rejected with actionable diagnostic message.
- **Image-only / scanned PDF** (`edge_scanned_image_only.pdf`) → detects `page_count > 0` with `0` extractable words across both `pypdf` and `pdfplumber` and flags as a scanned PDF instead of silently returning a 0% match.
- **Corrupted / malformed PDF & binary garbage** (`edge_corrupted.pdf`) → caught cleanly with structured error status.
- **Short-token false positives & domain generalization** → `word (1,2)` + `char_wb (3,5)` cosine matching avoids matching `Go` to `Google Analytics` while working across both technical and non-technical JDs without hardcoded skill lists.
- **LLM failure / missing API key** → runs out of the box in `Local NLP & Skill Engine (No-Key Mode)` and falls back cleanly if an optional key fails.
