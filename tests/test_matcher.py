"""Automated tests for ingestion, storage, skill matching, scoring, questions, and exports."""

from __future__ import annotations

from pathlib import Path

from backend.exporter import format_five_line_text, format_full_markdown
from backend.parser import clean_and_validate_jd, parse_resume_bytes
from backend.service import analyze_resume_against_jd
from backend.skills import extract_resume_skills


ROOT_DIR = Path(__file__).resolve().parent.parent
TEST_DATA_DIR = ROOT_DIR / "test_data"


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


def test_skill_extraction_avoids_false_positives() -> None:
    sample = "Built React dashboards and Google Analytics reports using Python and SQL."
    found = extract_resume_skills(sample)
    assert "React" in found
    assert "Python" in found
    assert "SQL" in found
    assert "Go" not in found
    assert "R" not in found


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
