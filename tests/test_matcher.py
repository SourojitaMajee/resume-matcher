"""Automated tests for ingestion, storage, skill matching, scoring, questions, and exports."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.exporter import format_five_line_text, format_full_markdown
from backend.parser import clean_and_validate_jd, parse_resume_bytes
from backend.service import analyze_resume_against_jd
from backend.skills import compare_skills


ROOT_DIR = Path(__file__).resolve().parent.parent
TEST_DATA_DIR = ROOT_DIR / "test_data"


@pytest.fixture(autouse=True)
def _isolate_tests_from_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local .env API keys from triggering live network calls during unit tests."""
    from backend import llm_client

    monkeypatch.setattr(llm_client, "_get_env_or_dotenv", lambda name: "")


def test_parse_real_pdf_resumes() -> None:
    strong_bytes = (TEST_DATA_DIR / "resume_strong_match.pdf").read_bytes()
    doc = parse_resume_bytes(strong_bytes, "resume_strong_match.pdf")
    assert doc.ok is True
    assert doc.status == "ok"
    assert doc.page_count >= 1
    assert doc.word_count >= 80
    assert "Ananya Sharma" in doc.text
    assert "FastAPI" in doc.text


def test_edge_cases_do_not_crash() -> None:
    empty_pdf = parse_resume_bytes((TEST_DATA_DIR / "edge_empty.pdf").read_bytes(), "edge_empty.pdf")
    assert empty_pdf.ok is False
    assert empty_pdf.status == "empty"

    empty_txt = parse_resume_bytes((TEST_DATA_DIR / "edge_empty.txt").read_bytes(), "edge_empty.txt")
    assert empty_txt.ok is False
    assert empty_txt.status == "empty"

    scanned_pdf = parse_resume_bytes(
        (TEST_DATA_DIR / "edge_scanned_image_only.pdf").read_bytes(),
        "edge_scanned_image_only.pdf",
    )
    assert scanned_pdf.ok is False
    assert scanned_pdf.status == "scanned_pdf"
    assert scanned_pdf.page_count == 1

    corrupted_pdf = parse_resume_bytes(
        (TEST_DATA_DIR / "edge_corrupted.pdf").read_bytes(),
        "edge_corrupted.pdf",
    )
    assert corrupted_pdf.ok is False
    assert corrupted_pdf.status == "malformed"

    binary_txt = parse_resume_bytes(b"\x00\x01\x02\x03\xff\xfe\x00\x00", "weird.txt")
    assert binary_txt.ok is False
    assert binary_txt.status == "malformed"

    unsupported = parse_resume_bytes(b"hello world", "resume.docx")
    assert unsupported.ok is False
    assert unsupported.status == "unsupported"

    jd_ok, _, jd_err = clean_and_validate_jd("   ")
    assert jd_ok is False
    assert jd_err is not None


def test_cosine_skill_matching_avoids_false_positives() -> None:
    jd = (
        "Required Qualifications:\n"
        "- Strong Python and SQL skills for backend reporting.\n"
        "- Experience building React web dashboards.\n"
        "- Production Go (Golang) distributed systems programming.\n"
    )
    resume = "Built React dashboards and Google Analytics reports using Python and SQL."
    matched, missing = compare_skills(jd, resume)
    matched_text = " ".join(m.skill for m in matched)
    missing_text = " ".join(m.skill for m in missing)
    assert "Python" in matched_text
    assert "React" in matched_text
    assert "Go" in missing_text


def test_end_to_end_ranking_storage_questions_and_export(tmp_path: Path) -> None:
    jd_text = (TEST_DATA_DIR / "jd_fde.txt").read_text(encoding="utf-8")

    strong_report, _, strong_err = analyze_resume_against_jd(
        resume_bytes=(TEST_DATA_DIR / "resume_strong_match.pdf").read_bytes(),
        resume_filename="resume_strong_match.pdf",
        jd_text=jd_text,
        storage_base_dir=tmp_path,
    )
    assert strong_err is None
    assert strong_report is not None

    partial_report, _, partial_err = analyze_resume_against_jd(
        resume_bytes=(TEST_DATA_DIR / "resume_partial_match.txt").read_bytes(),
        resume_filename="resume_partial_match.txt",
        jd_text=jd_text,
        storage_base_dir=tmp_path,
    )
    assert partial_err is None
    assert partial_report is not None

    mismatch_report, _, mismatch_err = analyze_resume_against_jd(
        resume_bytes=(TEST_DATA_DIR / "resume_mismatch_marketing.pdf").read_bytes(),
        resume_filename="resume_mismatch_marketing.pdf",
        jd_text=jd_text,
        storage_base_dir=tmp_path,
    )
    assert mismatch_err is None
    assert mismatch_report is not None

    # Honest score ordering
    assert strong_report.overall_score >= 75
    assert strong_report.overall_score > partial_report.overall_score > mismatch_report.overall_score
    assert mismatch_report.overall_score < 40

    # Saved artifacts written inside storage folder
    art = strong_report.saved_artifacts
    assert art is not None
    assert Path(art.resume_txt_path).exists()
    assert Path(art.jd_txt_path).exists()
    assert Path(art.report_json_path).exists()
    assert Path(art.latest_resume_path).exists()
    assert Path(art.latest_jd_path).exists()

    # Exact 3 screening questions and exact 5-line summary
    for rep in (strong_report, partial_report, mismatch_report):
        assert len(rep.screening_questions) == 3
        assert len(rep.five_line_summary) == 5
        assert len(format_five_line_text(rep.five_line_summary).splitlines()) == 5
        assert "5-Line Recruiter Summary" in format_full_markdown(rep)


def test_invalid_llm_key_falls_back_gracefully(tmp_path: Path) -> None:
    jd_text = (TEST_DATA_DIR / "jd_fde.txt").read_text(encoding="utf-8")
    report, _, err = analyze_resume_against_jd(
        resume_bytes=(TEST_DATA_DIR / "resume_partial_match.txt").read_bytes(),
        resume_filename="resume_partial_match.txt",
        jd_text=jd_text,
        gemini_api_key="invalid-test-key",
        storage_base_dir=tmp_path,
    )
    assert err is None
    assert report is not None
    assert len(report.screening_questions) == 3
    assert "Fallback" in report.engine_mode


def test_optional_llm_end_to_end_judgment_and_guardrail(tmp_path: Path, monkeypatch) -> None:
    import json
    from backend import llm_client

    fake_payload = json.dumps(
        {
            "overall_score": 71,
            "fit_judgment": "Strong Python/FastAPI/RAG alignment, but missing customer-facing discovery and Kubernetes.",
            "matched_skills": [
                {
                    "skill": "Python & FastAPI",
                    "importance": "required",
                    "evidence_snippet": "Built REST APIs in FastAPI serving 120,000+ daily requests.",
                    "jd_context": "Strong proficiency building REST APIs with FastAPI or Django.",
                },
                {
                    "skill": "RAG & LLMs",
                    "importance": "required",
                    "evidence_snippet": "Implemented an internal RAG support assistant using Python, OpenAI API, and FAISS.",
                    "jd_context": "Practical experience integrating LLMs, RAG pipelines, and prompt engineering.",
                },
            ],
            "missing_skills": [
                {
                    "skill": "Customer Discovery",
                    "importance": "required",
                    "jd_context": "Proven customer-facing / stakeholder management experience.",
                },
                {
                    "skill": "Kubernetes",
                    "importance": "preferred",
                    "jd_context": "Experience with Kubernetes (K8s) and AWS or GCP cloud deployments.",
                },
            ],
            "questions": [
                {
                    "target_type": "missing_skill",
                    "target_label": "Missing Required Skill: Customer Discovery",
                    "question": "Have you worked directly with external enterprise users to scope ambiguous requirements?",
                    "rationale": "Core FDE customer responsibility.",
                    "what_good_looks_like": "Shares a concrete discovery-to-prototype example.",
                },
                {
                    "target_type": "missing_skill",
                    "target_label": "Missing Preferred Skill: Kubernetes",
                    "question": "How have you handled container orchestration or scaling beyond single-node Docker?",
                    "rationale": "Checks production deployment readiness.",
                    "what_good_looks_like": "Explains pods, services, health checks, and debugging.",
                },
                {
                    "target_type": "project_claim",
                    "target_label": "Claim Probe: RAG Assistant",
                    "question": "Walk through how you measured the 32% ticket triage reduction on your FAISS RAG assistant.",
                    "rationale": "Verifies technical ownership and metrics.",
                    "what_good_looks_like": "Details baseline metrics, retrieval evaluation, and trade-offs.",
                },
            ],
        }
    )
    monkeypatch.setattr(llm_client, "_call_gemini_free", lambda prompt, api_key: fake_payload)

    jd_text = (TEST_DATA_DIR / "jd_fde.txt").read_text(encoding="utf-8")

    # End-to-end LLM judgment drives score, matched skills, missing skills, summary, and questions
    partial_report, _, err = analyze_resume_against_jd(
        resume_bytes=(TEST_DATA_DIR / "resume_partial_match.txt").read_bytes(),
        resume_filename="resume_partial_match.txt",
        jd_text=jd_text,
        gemini_api_key="mock-key",
        storage_base_dir=tmp_path,
    )
    assert err is None
    assert partial_report is not None
    assert partial_report.engine_mode == "LLM End-to-End (Gemini 3.8 Flash) + Delta Guardrails"
    assert partial_report.overall_score == 71
    assert partial_report.required_matched_count == 2
    assert partial_report.required_total_count == 3
    assert partial_report.preferred_matched_count == 0
    assert partial_report.preferred_total_count == 1
    assert [s.skill for s in partial_report.matched_skills] == ["Python & FastAPI", "RAG & LLMs"]
    assert [s.skill for s in partial_report.missing_skills] == ["Customer Discovery", "Kubernetes"]
    assert partial_report.score_breakdown[0].name == "LLM End-to-End Role Judgment (Gemini 3.8 Flash)"
    assert partial_report.score_breakdown[0].raw_score == 71.0
    assert "Deterministic Cross-Check" in partial_report.score_breakdown[1].name
    assert "Required Skills: 2/3" in partial_report.five_line_summary[0]

    # Delta guardrail: if LLM gives 92% despite <35% required skills matched, cap at 54%
    inflated_payload = json.loads(fake_payload)
    inflated_payload["overall_score"] = 92
    inflated_payload["matched_skills"] = [
        {
            "skill": "Communication",
            "importance": "required",
            "evidence_snippet": "Led weekly standups.",
            "jd_context": "Strong communication.",
        }
    ]
    inflated_payload["missing_skills"] = [
        {"skill": f"Required Skill {i}", "importance": "required", "jd_context": f"Req {i}"}
        for i in range(1, 5)
    ]
    monkeypatch.setattr(llm_client, "_call_gemini_free", lambda prompt, api_key: json.dumps(inflated_payload))

    capped_report, _, cap_err = analyze_resume_against_jd(
        resume_bytes=(TEST_DATA_DIR / "resume_mismatch_marketing.pdf").read_bytes(),
        resume_filename="resume_mismatch_marketing.pdf",
        jd_text=jd_text,
        gemini_api_key="mock-key",
        storage_base_dir=tmp_path,
    )
    assert cap_err is None
    assert capped_report is not None
    assert capped_report.overall_score == 54
    assert any("capped at 54%" in w for w in capped_report.warnings)


def test_optional_llm_end_to_end_for_non_tech_jd(tmp_path: Path, monkeypatch) -> None:
    import json
    from backend import llm_client

    fake_payload = json.dumps(
        {
            "overall_score": 86,
            "fit_judgment": "Strong HR Assistant fit with direct onboarding, HRIS, and compliance experience.",
            "matched_skills": [
                {
                    "skill": "Employee Orientation",
                    "importance": "required",
                    "evidence_snippet": "Coordinated onboarding sessions for 45+ new hires.",
                    "jd_context": "Coordinate employee orientation and training logistics.",
                },
                {
                    "skill": "HRIS Recordkeeping",
                    "importance": "required",
                    "evidence_snippet": "Maintained confidential HRIS records.",
                    "jd_context": "HRIS database management and recordkeeping.",
                },
            ],
            "missing_skills": [
                {
                    "skill": "Company-wide Committee Facilitation",
                    "importance": "preferred",
                    "jd_context": "Company-wide committee facilitation and participation.",
                }
            ],
            "questions": [
                {
                    "target_type": "missing_skill",
                    "target_label": "Committee Facilitation",
                    "question": "Have you helped coordinate cross-team employee committees or events?",
                    "rationale": "Core HR assistant duty.",
                    "what_good_looks_like": "Gives concrete stakeholder coordination example.",
                },
                {
                    "target_type": "partial_skill",
                    "target_label": "Labor Law Compliance",
                    "question": "How did you verify compliance during HR audits?",
                    "rationale": "Checks regulatory accuracy.",
                    "what_good_looks_like": "Explains audit checklists and confidentiality.",
                },
                {
                    "target_type": "project_claim",
                    "target_label": "Onboarding 45+ New Hires",
                    "question": "What part of the 45+ hire onboarding workflow did you own end-to-end?",
                    "rationale": "Verifies direct ownership.",
                    "what_good_looks_like": "Clear personal responsibilities and error-reduction steps.",
                },
            ],
        }
    )
    monkeypatch.setattr(llm_client, "_call_groq_free", lambda prompt, api_key: fake_payload)

    hr_jd = (
        "Job Title: Human Resources Assistant\n"
        "Responsibilities: Coordinate employee orientation, HRIS recordkeeping, employee relations, "
        "and compliance with labor regulations."
    )
    hr_resume = (
        "Priya Nair\nHuman Resources Coordinator with 2+ years supporting employee orientation, "
        "HRIS recordkeeping, training logistics, and compliance audits.\n"
        "- Coordinated onboarding sessions for 45+ new hires and maintained confidential HRIS records."
    ).encode("utf-8")

    report, _, err = analyze_resume_against_jd(
        resume_bytes=hr_resume,
        resume_filename="priya_hr.txt",
        jd_text=hr_jd,
        groq_api_key="mock-groq-key",
        storage_base_dir=tmp_path,
    )
    assert err is None
    assert report is not None
    assert report.engine_mode == "LLM End-to-End (Groq GPT-OSS-120B) + Delta Guardrails"
    assert report.overall_score == 86
    assert report.fit_tier == "Strong Fit — Fast-Track to Screen"
    assert len(report.matched_skills) == 2
    assert len(report.missing_skills) == 1


def test_llm_client_edge_cases_and_gemini_to_groq_fallback(tmp_path: Path, monkeypatch) -> None:
    import json
    import pytest
    from backend import llm_client

    # 1. _extract_json_block handles <think> blocks, prose, fences, and inner braces cleanly
    fenced_with_braces = (
        '<think>Let me analyze {some: "draft"} before replying.</think>\n'
        'Here is the evaluation:\n'
        '```json\n{"overall_score": 77, "fit_judgment": "Used {dict} & {set} cleanly."}\n```\n'
        'Hope that helps!'
    )
    extracted = llm_client._extract_json_block(fenced_with_braces)
    assert extracted == {"overall_score": 77, "fit_judgment": "Used {dict} & {set} cleanly."}

    long_marker = "END_OF_LONG_RESUME_MARKER"
    long_resume = ("Experience building Python APIs.\n" * 250) + long_marker
    long_jd = ("Required: Python and SQL.\n" * 200) + "END_OF_LONG_JD_MARKER"
    e2e_prompt = llm_client._build_end_to_end_prompt(long_jd, long_resume)
    assert long_marker in e2e_prompt and "END_OF_LONG_JD_MARKER" in e2e_prompt
    assert "Return valid JSON ONLY" in e2e_prompt

    # 3. _call_gemini_free omits temperature & filters thought parts; _call_groq_free sets temperature=0
    captured_payloads: list[dict] = []
    fake_json_body: dict = {"candidates": [{"finishReason": "SAFETY"}]}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return fake_json_body

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, *args, **kwargs):
            captured_payloads.append(kwargs.get("json", {}))
            return _FakeResp()

    monkeypatch.setattr(llm_client.httpx, "Client", _FakeClient)
    with pytest.raises(ValueError, match="Gemini response"):
        llm_client._call_gemini_free("prompt", "fake-key")
    gem_cfg = captured_payloads[-1]["generationConfig"]
    assert "temperature" not in gem_cfg
    assert gem_cfg["maxOutputTokens"] == 4096
    assert gem_cfg["thinkingConfig"] == {"thinkingLevel": "LOW"}

    fake_json_body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "internal thinking..."},
                        {"text": '{"overall_score": 88}'},
                    ]
                }
            }
        ]
    }
    assert llm_client._call_gemini_free("prompt", "fake-key") == '{"overall_score": 88}'

    fake_json_body = {"choices": [{"message": {"content": '{"overall_score": 85}'}}]}
    assert llm_client._call_groq_free("prompt", "fake-groq-key") == '{"overall_score": 85}'
    assert captured_payloads[-1]["temperature"] == 0
    assert captured_payloads[-1]["reasoning_effort"] == "low"
    assert captured_payloads[-1]["max_completion_tokens"] == 4096

    # 4. If Gemini fails when both keys exist, falls back to Groq before local NLP
    groq_payload = json.dumps(
        {
            "overall_score": 82,
            "fit_judgment": "Strong alignment evaluated via Groq fallback.",
            "matched_skills": [
                {
                    "skill": "Python",
                    "importance": "required",
                    "evidence_snippet": "Built FastAPI services in Python.",
                    "jd_context": "2+ years in Python.",
                }
            ],
            "missing_skills": [],
            "questions": [
                {
                    "target_type": "partial_skill",
                    "target_label": "Python Depth",
                    "question": "How did you structure async endpoints?",
                    "rationale": "Checks production depth.",
                    "what_good_looks_like": "Covers concurrency and error handling.",
                },
                {
                    "target_type": "project_claim",
                    "target_label": "API Latency",
                    "question": "How did you benchmark latency?",
                    "rationale": "Checks measurement rigor.",
                    "what_good_looks_like": "Cites p95 metrics.",
                },
                {
                    "target_type": "project_claim",
                    "target_label": "Testing",
                    "question": "How did you test database migrations?",
                    "rationale": "Checks reliability.",
                    "what_good_looks_like": "Explains test fixtures and rollback.",
                },
            ],
        }
    )
    monkeypatch.setattr(
        llm_client,
        "_call_gemini_free",
        lambda prompt, api_key: (_ for _ in ()).throw(RuntimeError("429 Quota Exceeded")),
    )
    monkeypatch.setattr(llm_client, "_call_groq_free", lambda prompt, api_key: groq_payload)

    jd_text = (TEST_DATA_DIR / "jd_fde.txt").read_text(encoding="utf-8")
    report, _, err = analyze_resume_against_jd(
        resume_bytes=(TEST_DATA_DIR / "resume_partial_match.txt").read_bytes(),
        resume_filename="resume_partial_match.txt",
        jd_text=jd_text,
        gemini_api_key="gem-key",
        groq_api_key="grq-key",
        storage_base_dir=tmp_path,
    )
    assert err is None
    assert report is not None
    assert report.engine_mode == "LLM End-to-End (Groq GPT-OSS-120B) + Delta Guardrails"
    assert report.overall_score == 82
    assert report.missing_skills == []
    assert any("fell back to Groq GPT-OSS-120B" in w for w in report.warnings)


def test_word_and_char_wb_alignment_for_nontech_and_morphological_variants() -> None:
    from backend.matcher import score_resume_against_jd

    hr_jd = (
        "Job Title: Human Resources Assistant\n"
        "Key Responsibilities:\n"
        "- Coordinate employee orientation, training logistics, and related recordkeeping.\n"
        "- Maintain accurate employee files and update HRIS databases.\n"
        "- Assist with employee safety, welfare, wellness, and health reporting.\n"
        "Qualifications:\n"
        "- Proficiency in Microsoft Excel.\n"
        "- General knowledge of employment law and standard HR practices.\n"
    )
    hr_resume = (
        "Priya Nair\n"
        "Human Resources Coordinator with 2+ years supporting employee orientation and HRIS records.\n"
        "- Coordinated onboarding sessions and training logistics for 45+ hires.\n"
        "- Maintained confidential HRIS records, employee files, and health/safety reporting logs.\n"
        "- Applied employment law practices and built compensation trackers in Microsoft Excel.\n"
    )
    mkt_resume = (
        "Rahul Verma\n"
        "Growth Marketing Manager with 4+ years in Meta Ads, SEO, and paid acquisition.\n"
        "- Managed $50k/month paid social campaigns and boosted ROAS by 35%.\n"
    )

    hr_score = score_resume_against_jd(hr_jd, hr_resume)
    mkt_score = score_resume_against_jd(hr_jd, mkt_resume)

    assert hr_score["required_total_count"] >= 4
    assert hr_score["required_matched_count"] >= 4
    assert hr_score["overall_score"] >= 65
    assert mkt_score["required_matched_count"] == 0
    assert mkt_score["overall_score"] < 30


def test_short_bullets_prose_jd_metrics_education_and_no_duplicate_questions() -> None:
    from backend.matcher import METRIC_RE, _estimate_resume_years
    from backend.questions import generate_local_questions
    from backend.schemas import SkillMatch
    from backend.skills import extract_jd_requirements

    # A. Short skill bullets are preserved
    short_jd = "Skills:\n- Python, SQL\n- FastAPI / REST\n- Docker & AWS\n"
    reqs = extract_jd_requirements(short_jd)
    assert len(reqs) == 3

    # B. Prose-only JD without bullets or section headers still extracts requirements
    prose_jd = (
        "We are looking for a backend engineer who can build FastAPI services. "
        "You will manage PostgreSQL databases and deploy containerized apps on AWS."
    )
    prose_reqs = extract_jd_requirements(prose_jd)
    assert len(prose_reqs) == 2

    # C. Unpunctuated engineering metrics match while bare 4-digit years do not
    assert METRIC_RE.search("Reduced latency to 120 ms for 50k users and 10M rows in 2.5s")
    assert METRIC_RE.search("Served 120 ms p95")
    assert not METRIC_RE.search("Graduated in 2025")

    # D. Education spans do not inflate estimated work experience years
    fresh_grad_resume = (
        "Education:\n"
        "B.Tech Computer Science, NIT Durgapur (2022 - 2026)\n"
        "Projects:\n"
        "- Built a FastAPI service handling 50k users.\n"
    )
    yrs, _ = _estimate_resume_years(fresh_grad_resume)
    assert yrs is None

    # E. Q1/Q2 depth probes and Q3 claim probe do not quote the exact same bullet
    claim_a = "Built a low-latency FastAPI retrieval pipeline serving 50k users at 120 ms p95."
    claim_b = "Automated GitHub Actions CI/CD workflows with 95% pytest coverage."
    matched = [
        SkillMatch(skill="FastAPI", importance="required", matched=True, evidence_snippet=claim_a),
        SkillMatch(skill="CI/CD", importance="required", matched=True, evidence_snippet=claim_b),
    ]
    qs = generate_local_questions(matched_skills=matched, missing_skills=[], project_claims=[claim_a, claim_b])
    assert len(qs) == 3
    assert claim_a not in qs[2].question
