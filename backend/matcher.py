"""Transparent scoring engine: skill coverage, TF-IDF similarity, and experience alignment."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from sklearn.metrics.pairwise import cosine_similarity

from backend.schemas import ScoreComponent, SkillMatch
from backend.skills import build_lexical_union, compare_skills, compute_cosine_scores, merge_wrapped_lines


METRIC_RE = re.compile(
    r"(?:\d+(?:\.\d+)?%|\$[\d,.]+[kKmMbB]?|\b\d+(?:\.\d+)?x\b|\b\d{1,3}(?:,\d{3})+\+?|\b\d+\+|"
    r"\b\d+(?:\.\d+)?\s*(?:k|m|b|ms|sec|s|hrs|hours|users|requests|rps)\b)",
    re.IGNORECASE,
)
YEARS_MENTION_RE = re.compile(r"(\d{1,2})\s*(?:\+|plus)?\s*(?:-\s*(\d{1,2})\s*)?(?:years?|yrs?)\b", re.IGNORECASE)
DATE_RANGE_RE = re.compile(r"\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(20\d{2}|present|current|now)\b", re.IGNORECASE)
_EDU_LINE_RE = re.compile(
    r"\b(?:b\.?tech|b\.?e|b\.?sc|b\.?a|m\.?tech|m\.?sc|m\.?s|mba|ph\.?d|"
    r"bachelor|master|university|college|institute|school|class\s+x(?:ii)?|cbse|icse|cgpa|gpa)\b",
    re.IGNORECASE,
)


def extract_project_claims(
    resume_text: str,
    jd_text: str = "",
    max_claims: int = 8,
) -> list[str]:
    """Extract high-signal resume claims ranked by JD cosine similarity and quantified impact."""
    candidates: list[str] = []
    seen_lower: set[str] = set()

    for line in merge_wrapped_lines(resume_text, min_len=24):
        if len(line) > 260:
            continue
        low = line.lower()
        # Skip bare skills-list or contact lines; keep experience/project statements
        if low.startswith(("skills:", "languages:", "frameworks:", "tools:")) or (
            "|" in line and "@" in line
        ):
            continue
        if low in seen_lower:
            continue
        seen_lower.add(low)
        candidates.append(line)

    if not candidates:
        return []

    sims = [0.0] * len(candidates)
    if jd_text.strip():
        score_matrix = compute_cosine_scores([jd_text], candidates)
        if score_matrix is not None:
            sims = score_matrix[0]

    scored_lines: list[tuple[float, str]] = []
    for line, sim in zip(candidates, sims):
        has_metric = bool(METRIC_RE.search(line))
        # Filter out pure date/header lines with neither JD alignment nor quantified impact
        if jd_text.strip() and sim < 0.02 and not has_metric:
            continue
        rank_score = sim + (0.08 if has_metric else 0.0) + (0.02 if len(line) >= 45 else 0.0)
        scored_lines.append((rank_score, line))

    scored_lines.sort(key=lambda item: item[0], reverse=True)
    return [line for _, line in scored_lines[:max_claims]]


def _extract_jd_years(jd_text: str) -> int | None:
    candidates: list[int] = []
    for m in YEARS_MENTION_RE.finditer(jd_text):
        low = int(m.group(1))
        if 0 <= low <= 20:
            candidates.append(low)
    return min(candidates) if candidates else None


def _estimate_resume_years(resume_text: str) -> tuple[float | None, str]:
    explicit_years = [
        int(m.group(1))
        for m in YEARS_MENTION_RE.finditer(resume_text)
        if 0 <= int(m.group(1)) <= 30
    ]
    if explicit_years:
        yrs = float(max(explicit_years))
        return yrs, f"Explicitly mentions {int(yrs)}+ years of experience"

    current_year = datetime.now().year
    ranges: list[tuple[int, int]] = []
    for line in resume_text.splitlines():
        if _EDU_LINE_RE.search(line):
            continue
        for m in DATE_RANGE_RE.finditer(line):
            start_y = int(m.group(1))
            end_raw = m.group(2).lower()
            end_y = current_year if end_raw in {"present", "current", "now"} else int(end_raw)
            if 1990 <= start_y <= end_y <= current_year + 1:
                ranges.append((start_y, end_y))

    if ranges:
        # Merge overlapping year spans conservatively
        ranges.sort()
        merged: list[list[int]] = []
        for s, e in ranges:
            if not merged or s > merged[-1][1]:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)
        total_span = sum(max(0.5, float(e - s)) for s, e in merged)
        return round(total_span, 1), f"Estimated ~{round(total_span, 1)} yrs across dated roles"

    return None, "No explicit years or date ranges detected"


def _compute_tfidf_similarity(jd_text: str, resume_text: str) -> tuple[float, float, list[str]]:
    """Return (raw_cosine_0_to_1, calibrated_score_0_to_100, top_overlapping_terms)."""
    union = build_lexical_union(word_weight=0.65, char_weight=0.35)
    try:
        matrix = union.fit_transform([jd_text, resume_text])
    except ValueError:
        return 0.0, 0.0, []

    raw_cos = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    # Blended word (1,2) + char_wb (3,5) baseline noise sits near ~0.03; scale calibrated span to 0..100
    calibrated = round(min(100.0, max(0.0, (raw_cos - 0.03) * 260.0)), 1)

    word_vec = union.named_transformers["word"]
    feature_names = word_vec.get_feature_names_out()
    n_word = len(feature_names)
    jd_vec = matrix[0, :n_word].toarray()[0]
    res_vec = matrix[1, :n_word].toarray()[0]
    overlap_weights = jd_vec * res_vec
    top_indices = overlap_weights.argsort()[::-1][:8]
    top_terms = [
        str(feature_names[idx])
        for idx in top_indices
        if overlap_weights[idx] > 0
    ]
    return round(raw_cos, 3), calibrated, top_terms


def _score_experience_alignment(
    jd_text: str,
    resume_text: str,
    claims: list[str],
) -> tuple[float, dict[str, Any], str]:
    jd_years = _extract_jd_years(jd_text)
    resume_years, resume_years_note = _estimate_resume_years(resume_text)
    quantified_claims = sum(1 for c in claims if METRIC_RE.search(c))

    # Years component (up to 60 pts of this sub-score)
    if jd_years is None:
        years_pts = 48.0 if (resume_years is not None or len(claims) >= 2) else 30.0
        years_note = "JD does not mandate specific years; evaluated via project/role depth."
    elif resume_years is None:
        years_pts = 25.0
        years_note = f"JD asks for {jd_years}+ yrs; candidate years unclear from resume."
    elif resume_years >= jd_years:
        years_pts = 60.0
        years_note = f"Meets/exceeds JD requirement ({resume_years} yrs vs {jd_years}+ yrs asked)."
    elif jd_years > 0:
        ratio = max(0.25, resume_years / jd_years)
        years_pts = round(60.0 * ratio, 1)
        years_note = f"Below JD target ({resume_years} yrs estimated vs {jd_years}+ yrs asked)."
    else:
        years_pts = 60.0
        years_note = "Entry-level friendly JD."

    # Evidence/project depth component (up to 40 pts of this sub-score)
    claim_pts = min(25.0, len(claims) * 5.0)
    metric_pts = min(15.0, quantified_claims * 5.0)
    total = round(min(100.0, years_pts + claim_pts + metric_pts), 1)

    exp_summary: dict[str, Any] = {
        "jd_years_requested": jd_years,
        "resume_years_estimated": resume_years,
        "resume_years_note": resume_years_note,
        "project_claims_count": len(claims),
        "quantified_claims_count": quantified_claims,
    }
    explanation = (
        f"{years_note} Found {len(claims)} concrete project/work claim(s) "
        f"({quantified_claims} quantified with metrics)."
    )
    return total, exp_summary, explanation


def _count_by_importance(
    matched: list[SkillMatch],
    missing: list[SkillMatch],
) -> tuple[int, int, int, int]:
    """Return (req_matched, req_total, pref_matched, pref_total)."""
    req_matched = sum(1 for s in matched if s.importance == "required")
    req_missing = sum(1 for s in missing if s.importance == "required")
    pref_matched = sum(1 for s in matched if s.importance == "preferred")
    pref_missing = sum(1 for s in missing if s.importance == "preferred")
    return req_matched, req_matched + req_missing, pref_matched, pref_matched + pref_missing


def score_resume_against_jd(
    jd_text: str,
    resume_text: str,
) -> dict[str, Any]:
    """Run deterministic requirement matching, TF-IDF similarity, and experience alignment."""
    matched, missing = compare_skills(jd_text, resume_text)
    claims = extract_project_claims(resume_text, jd_text=jd_text)
    raw_cos, tfidf_score, overlap_terms = _compute_tfidf_similarity(jd_text, resume_text)

    req_matched, req_total, pref_matched, pref_total = _count_by_importance(matched, missing)

    # Component 1: Weighted Requirement Coverage
    total_skill_weight = (req_total * 2.0) + (pref_total * 1.0)
    if total_skill_weight > 0:
        earned_skill_weight = (req_matched * 2.0) + (pref_matched * 1.0)
        skill_score = round((earned_skill_weight / total_skill_weight) * 100.0, 1)
        skill_explanation = (
            f"Matched {req_matched}/{req_total} required requirements (2x weight) and "
            f"{pref_matched}/{pref_total} preferred requirements (1x weight)."
        )
        skill_weight, sim_weight, exp_weight = 0.55, 0.25, 0.20
    else:
        skill_score = tfidf_score
        skill_explanation = (
            "No bulleted requirements detected in JD; falling back to document cosine overlap."
        )
        skill_weight, sim_weight, exp_weight = 0.25, 0.50, 0.25

    exp_score, exp_summary, exp_explanation = _score_experience_alignment(jd_text, resume_text, claims)
    exp_summary["top_overlapping_terms"] = overlap_terms

    sim_explanation = (
        f"Blended word (1-2) + char_wb (3-5) TF-IDF cosine = {raw_cos:.3f} (scaled to {tfidf_score}/100). "
        + (f"Top shared terms: {', '.join(overlap_terms[:5])}." if overlap_terms else "Minimal phrase overlap.")
    )

    components = [
        ScoreComponent(
            name="Skill Coverage (Required & Preferred)",
            raw_score=skill_score,
            weight=skill_weight,
            weighted_points=round(skill_score * skill_weight, 1),
            explanation=skill_explanation,
        ),
        ScoreComponent(
            name="Content & Domain Similarity (TF-IDF)",
            raw_score=tfidf_score,
            weight=sim_weight,
            weighted_points=round(tfidf_score * sim_weight, 1),
            explanation=sim_explanation,
        ),
        ScoreComponent(
            name="Experience & Project Claim Depth",
            raw_score=exp_score,
            weight=exp_weight,
            weighted_points=round(exp_score * exp_weight, 1),
            explanation=exp_explanation,
        ),
    ]

    overall_score, fit_tier, warnings = _finalize_score(
        components=components,
        req_matched_count=req_matched,
        req_total_count=req_total,
    )

    return {
        "overall_score": overall_score,
        "fit_tier": fit_tier,
        "required_matched_count": req_matched,
        "required_total_count": req_total,
        "preferred_matched_count": pref_matched,
        "preferred_total_count": pref_total,
        "matched_skills": matched,
        "missing_skills": missing,
        "score_breakdown": components,
        "experience_summary": exp_summary,
        "project_claims": claims,
        "warnings": warnings,
    }


def _finalize_score(
    components: list[ScoreComponent],
    req_matched_count: int,
    req_total_count: int,
) -> tuple[int, str, list[str]]:
    """Sum weighted component points, apply missing-core-skills guardrail, and assign fit tier."""
    raw_overall = sum(c.weighted_points for c in components)
    warnings: list[str] = []

    # Guardrail (Delta validation): prevent inflated score if most required skills are missing
    if req_total_count >= 3:
        req_ratio = req_matched_count / req_total_count
        if req_ratio < 0.35 and raw_overall > 54:
            raw_overall = 54.0
            warnings.append(
                f"Score capped at 54% because fewer than 35% of required JD skills "
                f"({req_matched_count}/{req_total_count}) were evidenced in the resume."
            )

    overall_score = int(round(min(100.0, max(0.0, raw_overall))))

    if overall_score >= 75:
        fit_tier = "Strong Fit — Fast-Track to Screen"
    elif overall_score >= 50:
        fit_tier = "Moderate Fit — Screen with Targeted Probes"
    else:
        fit_tier = "Weak Fit — Significant Skill Gaps"

    return overall_score, fit_tier, warnings


def build_llm_end_to_end_scoring(
    local_scoring: dict[str, Any],
    llm_score: float,
    llm_judgment: str,
    llm_matched_skills: list[SkillMatch] | None = None,
    llm_missing_skills: list[SkillMatch] | None = None,
    provider_label: str | None = None,
) -> dict[str, Any]:
    """
    Use the LLM's end-to-end judgment (score, matched skills, missing gaps) as the primary
    evaluation while retaining deterministic NLP cross-checks and guardrails (Delta solutioning).
    """
    matched = llm_matched_skills if llm_matched_skills is not None else local_scoring["matched_skills"]
    missing = llm_missing_skills if llm_missing_skills is not None else local_scoring["missing_skills"]

    req_matched, req_total, pref_matched, pref_total = _count_by_importance(matched, missing)

    clamped_llm = round(min(100.0, max(0.0, float(llm_score))), 1)
    local_components: list[ScoreComponent] = local_scoring["score_breakdown"]
    local_skill_raw = local_components[0].raw_score if len(local_components) > 0 else 0.0
    local_tfidf_raw = local_components[1].raw_score if len(local_components) > 1 else 0.0
    local_exp_raw = local_components[2].raw_score if len(local_components) > 2 else 0.0
    local_overall = local_scoring["overall_score"]

    provider_tag = f" ({provider_label})" if provider_label else ""
    components = [
        ScoreComponent(
            name=f"LLM End-to-End Role Judgment{provider_tag}",
            raw_score=clamped_llm,
            weight=1.0,
            weighted_points=clamped_llm,
            explanation=llm_judgment,
        ),
        ScoreComponent(
            name="Deterministic Cross-Check (Delta Validation)",
            raw_score=float(local_overall),
            weight=0.0,
            weighted_points=0.0,
            explanation=(
                f"Local NLP baseline scored {local_overall}% "
                f"(Skill {local_skill_raw:.0f}%, TF-IDF {local_tfidf_raw:.0f}%, Exp {local_exp_raw:.0f}%)."
            ),
        ),
    ]

    overall_score, fit_tier, warnings = _finalize_score(
        components=components,
        req_matched_count=req_matched,
        req_total_count=req_total,
    )

    return {
        **local_scoring,
        "overall_score": overall_score,
        "fit_tier": fit_tier,
        "required_matched_count": req_matched,
        "required_total_count": req_total,
        "preferred_matched_count": pref_matched,
        "preferred_total_count": pref_total,
        "matched_skills": matched,
        "missing_skills": missing,
        "score_breakdown": components,
        "warnings": warnings,
    }
