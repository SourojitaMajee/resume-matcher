"""Backend service orchestration: ingest -> save to root folder -> score -> generate outputs."""

from __future__ import annotations

from pathlib import Path

from backend.exporter import build_five_line_summary
from backend.llm_client import try_analyze_with_llm
from backend.matcher import build_llm_end_to_end_scoring, score_resume_against_jd
from backend.parser import clean_and_validate_jd, parse_resume_bytes
from backend.questions import generate_local_questions
from backend.schemas import MatchReport, ParsedDocument, SavedArtifacts
from backend.storage import read_saved_pair, save_inputs_to_folder, save_report_json


def ingest_and_save_inputs(
    resume_bytes: bytes,
    resume_filename: str,
    jd_text: str,
    storage_base_dir: Path | None = None,
) -> tuple[ParsedDocument, str, SavedArtifacts | None, str | None]:
    """
    Parse the uploaded resume and pasted JD, then persist both as .txt inside root folder.

    Returns (parsed_resume_doc, cleaned_jd_text, saved_artifacts_or_none, validation_error_or_none).
    """
    resume_doc = parse_resume_bytes(resume_bytes, resume_filename)
    if not resume_doc.ok:
        return resume_doc, jd_text.strip(), None, resume_doc.error_message

    jd_ok, cleaned_jd, jd_error = clean_and_validate_jd(jd_text)
    if not jd_ok:
        return resume_doc, cleaned_jd, None, jd_error

    artifacts = save_inputs_to_folder(
        resume_text=resume_doc.text,
        jd_text=cleaned_jd,
        resume_filename=resume_doc.filename,
        base_dir=storage_base_dir,
    )
    return resume_doc, cleaned_jd, artifacts, None


def analyze_resume_against_jd(
    resume_bytes: bytes,
    resume_filename: str,
    jd_text: str,
    gemini_api_key: str | None = None,
    groq_api_key: str | None = None,
    storage_base_dir: Path | None = None,
) -> tuple[MatchReport | None, ParsedDocument, str | None]:
    """
    Full end-to-end backend pipeline:
    1. Parse resume (PDF/TXT/MD) and validate JD.
    2. Save extracted resume text and JD text into saved_inputs/ inside project root.
    3. Read saved text context from disk and score JD vs Resume transparently.
    4. Optionally enhance scoring & 3 screening questions via free-tier LLM (with local fallback).
    5. Build crisp 5-line recruiter summary and persist report.json.
    """
    resume_doc, cleaned_jd, artifacts, err = ingest_and_save_inputs(
        resume_bytes=resume_bytes,
        resume_filename=resume_filename,
        jd_text=jd_text,
        storage_base_dir=storage_base_dir,
    )
    if err or artifacts is None:
        return None, resume_doc, err

    # Read from the persisted folder inside root to keep context grounded in saved files
    saved_resume_text, saved_jd_text = read_saved_pair(artifacts)

    scoring = score_resume_against_jd(jd_text=saved_jd_text, resume_text=saved_resume_text)
    matched_skills = scoring["matched_skills"]
    missing_skills = scoring["missing_skills"]
    project_claims = scoring["project_claims"]

    llm_result = try_analyze_with_llm(
        jd_text=saved_jd_text,
        resume_text=saved_resume_text,
        gemini_api_key=gemini_api_key,
        groq_api_key=groq_api_key,
    )

    if llm_result.llm_score is not None and llm_result.llm_rationale is not None:
        scoring = build_llm_end_to_end_scoring(
            local_scoring=scoring,
            llm_score=llm_result.llm_score,
            llm_judgment=llm_result.llm_rationale,
            llm_matched_skills=llm_result.matched_skills,
            llm_missing_skills=llm_result.missing_skills,
            provider_label=llm_result.provider_label,
        )
        matched_skills = scoring["matched_skills"]
        missing_skills = scoring["missing_skills"]

    if llm_result.questions is not None:
        questions = llm_result.questions
    else:
        questions = generate_local_questions(
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            project_claims=project_claims,
        )

    all_warnings = list(resume_doc.warnings) + list(scoring["warnings"])
    if llm_result.warning:
        all_warnings.append(llm_result.warning)

    five_line = build_five_line_summary(
        overall_score=scoring["overall_score"],
        fit_tier=scoring["fit_tier"],
        filename=resume_doc.filename,
        req_matched=scoring["required_matched_count"],
        req_total=scoring["required_total_count"],
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        experience_summary=scoring["experience_summary"],
        questions=questions,
    )

    report = MatchReport(
        overall_score=scoring["overall_score"],
        fit_tier=scoring["fit_tier"],
        engine_mode=llm_result.engine_mode,
        required_matched_count=scoring["required_matched_count"],
        required_total_count=scoring["required_total_count"],
        preferred_matched_count=scoring["preferred_matched_count"],
        preferred_total_count=scoring["preferred_total_count"],
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        score_breakdown=scoring["score_breakdown"],
        experience_summary=scoring["experience_summary"],
        project_claims=project_claims,
        screening_questions=questions,
        five_line_summary=five_line,
        resume_doc=resume_doc,
        jd_word_count=len(saved_jd_text.split()),
        saved_artifacts=artifacts,
        warnings=all_warnings,
    )

    save_report_json(report)
    return report, resume_doc, None
