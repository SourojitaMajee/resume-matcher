"""Pydantic schemas for resume/JD ingestion, scoring, and recruiter exports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


DocumentStatus = Literal[
    "ok",
    "empty",
    "scanned_pdf",
    "malformed",
    "unsupported",
    "too_short",
]


class ParsedDocument(BaseModel):
    """Structured result of parsing an uploaded resume file or raw text."""

    ok: bool
    status: DocumentStatus
    text: str = ""
    filename: str = ""
    file_type: str = ""
    parser_used: str = ""
    page_count: int = 0
    word_count: int = 0
    char_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None


class SkillMatch(BaseModel):
    """Represents a single skill requirement from the JD and its match state."""

    skill: str
    importance: Literal["required", "preferred"] = "required"
    matched: bool
    evidence_snippet: str | None = None
    jd_context: str | None = None


class ScoreComponent(BaseModel):
    """Transparent sub-score contributing to the final weighted match score."""

    name: str
    raw_score: float = Field(ge=0.0, le=100.0)
    weight: float = Field(ge=0.0, le=1.0)
    weighted_points: float = Field(ge=0.0, le=100.0)
    explanation: str


class ScreeningQuestion(BaseModel):
    """A tailored screening question grounded in missing skills or resume claims."""

    number: int
    target_type: Literal["missing_skill", "partial_skill", "project_claim"]
    target_label: str
    question: str
    rationale: str
    what_good_looks_like: str


class SavedArtifacts(BaseModel):
    """Filesystem paths inside the root folder where inputs and outputs are stored."""

    run_id: str
    run_dir: str
    resume_txt_path: str
    jd_txt_path: str
    report_json_path: str
    latest_resume_path: str
    latest_jd_path: str


class MatchReport(BaseModel):
    """Complete evaluation report returned by the matching service."""

    overall_score: int = Field(ge=0, le=100)
    fit_tier: str
    engine_mode: str
    required_matched_count: int
    required_total_count: int
    preferred_matched_count: int
    preferred_total_count: int
    matched_skills: list[SkillMatch] = Field(default_factory=list)
    missing_skills: list[SkillMatch] = Field(default_factory=list)
    score_breakdown: list[ScoreComponent] = Field(default_factory=list)
    experience_summary: dict[str, Any] = Field(default_factory=dict)
    project_claims: list[str] = Field(default_factory=list)
    screening_questions: list[ScreeningQuestion] = Field(default_factory=list)
    five_line_summary: list[str] = Field(default_factory=list)
    resume_doc: ParsedDocument
    jd_word_count: int = 0
    saved_artifacts: SavedArtifacts | None = None
    warnings: list[str] = Field(default_factory=list)
