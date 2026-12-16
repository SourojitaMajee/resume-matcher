"""Recruiter-ready exports: crisp 5-line summary, Markdown brief, and JSON export."""

from __future__ import annotations

from backend.schemas import MatchReport, ScreeningQuestion, SkillMatch


def build_five_line_summary(
    overall_score: int,
    fit_tier: str,
    filename: str,
    req_matched: int,
    req_total: int,
    matched_skills: list[SkillMatch],
    missing_skills: list[SkillMatch],
    experience_summary: dict,
    questions: list[ScreeningQuestion],
) -> list[str]:
    """Produce a crisp, exactly-5-line recruiter summary for Slack, email, or ATS notes."""
    line1 = (
        f"1. Verdict: {overall_score}% Match ({fit_tier}) | "
        f"Resume: {filename} | Required Skills: {req_matched}/{req_total}"
    )

    top_matched = [s.skill for s in matched_skills[:6]]
    line2 = (
        "2. Matched Strengths: "
        + (", ".join(top_matched) if top_matched else "Minimal direct requirement overlap")
        + (f" (+{len(matched_skills) - 6} more)" if len(matched_skills) > 6 else "")
    )

    req_gaps = [s.skill for s in missing_skills if s.importance == "required"]
    pref_gaps = [s.skill for s in missing_skills if s.importance == "preferred"]
    if req_gaps:
        gap_str = "Must-Have: " + ", ".join(req_gaps[:5])
        if pref_gaps:
            gap_str += f" | Nice-to-Have: {', '.join(pref_gaps[:3])}"
    elif pref_gaps:
        gap_str = "Nice-to-Have only: " + ", ".join(pref_gaps[:5])
    else:
        gap_str = "No critical JD skill gaps detected"
    line3 = f"3. Skill Gaps: {gap_str}"

    yrs_note = experience_summary.get("resume_years_note", "Experience span unclear")
    claims_cnt = experience_summary.get("project_claims_count", 0)
    quant_cnt = experience_summary.get("quantified_claims_count", 0)
    line4 = f"4. Evidence & Depth: {yrs_note}; {claims_cnt} concrete claim(s) ({quant_cnt} quantified)."

    probe_labels = [q.target_label for q in questions[:3]]
    if overall_score >= 75:
        action = "Advance to 15-min screen"
    elif overall_score >= 50:
        action = "Conditional screen — probe gaps first"
    else:
        action = "Hold / pass unless adjacent experience bridges gaps"
    line5 = f"5. Next Step: {action}. Screen on: {'; '.join(probe_labels)}."

    return [line1, line2, line3, line4, line5]


def format_five_line_text(summary_lines: list[str]) -> str:
    """Join the 5-line summary as clean plain text ready to copy or download."""
    return "\n".join(summary_lines[:5])


def format_full_markdown(report: MatchReport) -> str:
    """Format the full MatchReport as a recruiter-friendly Markdown brief."""
    lines: list[str] = [
        f"# Resume vs. JD Match Brief — {report.resume_doc.filename}",
        "",
        f"- **Match Score:** {report.overall_score}% ({report.fit_tier})",
        f"- **Required Skills Met:** {report.required_matched_count}/{report.required_total_count}",
        f"- **Preferred Skills Met:** {report.preferred_matched_count}/{report.preferred_total_count}",
        f"- **Scoring Engine:** {report.engine_mode}",
        "",
        "## 5-Line Recruiter Summary",
        "```text",
        *report.five_line_summary,
        "```",
        "",
        "## Score Transparency Breakdown",
    ]
    for comp in report.score_breakdown:
        lines.append(
            f"- **{comp.name}**: {comp.raw_score:.1f}/100 × {comp.weight:.2f} = **{comp.weighted_points:.1f} pts** — {comp.explanation}"
        )

    lines.extend(["", "## Matched Skills (with Resume Evidence)"])
    if report.matched_skills:
        for s in report.matched_skills:
            ev = f' — *"{s.evidence_snippet}"*' if s.evidence_snippet else ""
            lines.append(f"- **{s.skill}** ({s.importance}){ev}")
    else:
        lines.append("- None identified.")

    lines.extend(["", "## Missing / Gap Skills"])
    if report.missing_skills:
        for s in report.missing_skills:
            ctx = f' — JD: *"{s.jd_context}"*' if s.jd_context else ""
            lines.append(f"- **{s.skill}** ({s.importance}){ctx}")
    else:
        lines.append("- None identified.")

    lines.extend(["", "## 3 Tailored Screening Questions"])
    for q in report.screening_questions:
        lines.extend(
            [
                f"### {q.number}. {q.target_label}",
                f"- **Question:** {q.question}",
                f"- **Why Ask:** {q.rationale}",
                f"- **What Good Looks Like:** {q.what_good_looks_like}",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"
