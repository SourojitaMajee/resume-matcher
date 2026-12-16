"""Transparent scoring engine: skill coverage, TF-IDF similarity, and experience alignment."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.schemas import ScoreComponent, SkillMatch
from backend.skills import compare_skills


ACTION_CLAIM_RE = re.compile(
    r"\b(built|designed|architected|developed|deployed|implemented|led|scaled|reduced|"
    r"improved|automated|optimized|integrated|migrated|launched|engineered|created)\b",
    re.IGNORECASE,
)
METRIC_RE = re.compile(r"(\d+(?:\.\d+)?%|\$\d+[\d,.]*[kKmMbB]?|\b\d+(?:\.\d+)?x\b|\b\d+\s*(?:ms|sec|s|hrs|hours|users|requests|rps|pipelines|models|clients)\b)", re.IGNORECASE)
YEARS_MENTION_RE = re.compile(r"(\d{1,2})\s*(?:\+|plus)?\s*(?:-\s*(\d{1,2})\s*)?(?:years?|yrs?)\b", re.IGNORECASE)
DATE_RANGE_RE = re.compile(r"\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(20\d{2}|present|current|now)\b", re.IGNORECASE)


def extract_project_claims(resume_text: str, max_claims: int = 8) -> list[str]:
    """Extract high-signal project or experience claims from resume bullets/lines."""
    scored_lines: list[tuple[int, str]] = []
    seen_lower: set[str] = set()

    for raw_line in resume_text.splitlines():
        line = raw_line.strip(" \t•-*▪◦")
        if len(line) < 28 or len(line) > 240:
            continue
        low = line.lower()
        if low in seen_lower:
            continue

        score = 0
        if ACTION_CLAIM_RE.search(line):
            score += 2
        if METRIC_RE.search(line):
            score += 3
        if any(tok in low for tok in ("project", "api", "pipeline", "model", "system", "platform", "service", "dashboard")):
            score += 1

        if score >= 2:
            seen_lower.add(low)
            scored_lines.append((score, line))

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
    for m in DATE_RANGE_RE.finditer(resume_text):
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
        return round(total_span, 1), f"Estimated ~{round(total_span, 1)} yrs across dated roles/education"

    return None, "No explicit years or date ranges detected"


def _compute_tfidf_similarity(jd_text: str, resume_text: str) -> tuple[float, float, list[str]]:
    """Return (raw_cosine_0_to_1, calibrated_score_0_to_100, top_overlapping_terms)."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=3000,
    )
    try:
        matrix = vectorizer.fit_transform([jd_text, resume_text])
    except ValueError:
        return 0.0, 0.0, []

    raw_cos = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    # Typical strong JD-resume TF-IDF cosine sits around 0.25-0.45; scale linearly & cap at 100
    calibrated = round(min(100.0, max(0.0, raw_cos * 235.0)), 1)

    feature_names = vectorizer.get_feature_names_out()
    jd_vec = matrix[0].toarray()[0]
    res_vec = matrix[1].toarray()[0]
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


def score_resume_against_jd(
    jd_text: str,
    resume_text: str,
) -> dict[str, Any]:
    """Run deterministic skill matching, TF-IDF similarity, and experience alignment."""
    matched, missing = compare_skills(jd_text, resume_text)
    claims = extract_project_claims(resume_text)
    raw_cos, tfidf_score, overlap_terms = _compute_tfidf_similarity(jd_text, resume_text)

    req_matched = [s for s in matched if s.importance == "required"]
    req_missing = [s for s in missing if s.importance == "required"]
    pref_matched = [s for s in matched if s.importance == "preferred"]
    pref_missing = [s for s in missing if s.importance == "preferred"]

    req_total = len(req_matched) + len(req_missing)
    pref_total = len(pref_matched) + len(pref_missing)

    # Component 1: Weighted Skill Coverage
    total_skill_weight = (req_total * 2.0) + (pref_total * 1.0)
    if total_skill_weight > 0:
        earned_skill_weight = (len(req_matched) * 2.0) + (len(pref_matched) * 1.0)
        skill_score = round((earned_skill_weight / total_skill_weight) * 100.0, 1)
        skill_explanation = (
            f"Matched {len(req_matched)}/{req_total} required skills (2x weight) and "
            f"{len(pref_matched)}/{pref_total} preferred skills (1x weight)."
        )
        skill_weight = 0.55
        sim_weight = 0.25
        exp_weight = 0.20
    else:
        # Fallback if JD has no recognized taxonomy skills (e.g., purely non-tech JD)
        skill_score = tfidf_score
        skill_explanation = (
            "No standardized technical skills detected in JD; falling back to keyword/content overlap."
        )
        skill_weight = 0.25
        sim_weight = 0.50
        exp_weight = 0.25

    exp_score, exp_summary, exp_explanation = _score_experience_alignment(jd_text, resume_text, claims)
    exp_summary["top_overlapping_terms"] = overlap_terms

    sim_explanation = (
        f"TF-IDF bigram cosine similarity = {raw_cos:.3f} (scaled to {tfidf_score}/100). "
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

    raw_overall = sum(c.weighted_points for c in components)
    warnings: list[str] = []

    # Guardrail (Delta validation): prevent inflated score if most required skills are missing
    if req_total >= 3:
        req_ratio = len(req_matched) / req_total
        if req_ratio < 0.35 and raw_overall > 54:
            raw_overall = 54.0
            warnings.append(
                f"Score capped at 54% because fewer than 35% of required JD skills "
                f"({len(req_matched)}/{req_total}) were evidenced in the resume."
            )

    overall_score = int(round(min(100.0, max(0.0, raw_overall))))

    if overall_score >= 75:
        fit_tier = "Strong Fit — Fast-Track to Screen"
    elif overall_score >= 50:
        fit_tier = "Moderate Fit — Screen with Targeted Probes"
    else:
        fit_tier = "Weak Fit — Significant Skill Gaps"

    return {
        "overall_score": overall_score,
        "fit_tier": fit_tier,
        "required_matched_count": len(req_matched),
        "required_total_count": req_total,
        "preferred_matched_count": len(pref_matched),
        "preferred_total_count": pref_total,
        "matched_skills": matched,
        "missing_skills": missing,
        "score_breakdown": components,
        "experience_summary": exp_summary,
        "project_claims": claims,
        "warnings": warnings,
    }
