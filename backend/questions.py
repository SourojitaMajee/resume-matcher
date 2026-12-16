"""Local deterministic generator for 3 tailored screening questions (no API key required)."""

from __future__ import annotations

from backend.schemas import ScreeningQuestion, SkillMatch


def _short_quote(text: str, max_len: int = 120) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


def _build_missing_skill_question(
    number: int,
    missing_skill: SkillMatch,
    matched_skills: list[SkillMatch],
) -> ScreeningQuestion:
    adjacent = [m.skill for m in matched_skills[:2]]
    bridge = (
        f"You have experience with {', '.join(adjacent)}, though this JD requirement was not clearly evidenced on your resume. "
        if adjacent
        else "This JD requirement was not clearly evidenced on your resume. "
    )
    req_quote = _short_quote(missing_skill.jd_context or missing_skill.skill, 110)
    importance_tag = "Must-Have Gap" if missing_skill.importance == "required" else "Preferred Skill Gap"

    return ScreeningQuestion(
        number=number,
        target_type="missing_skill",
        target_label=f"Missing {missing_skill.importance.title()} Requirement: {missing_skill.skill}",
        question=(
            f"{bridge}Walk me through any hands-on exposure you have to \"{req_quote}\" "
            "(or an equivalent workflow), and how you would ramp up on it in this role."
        ),
        rationale=f"{importance_tag} — verify practical exposure or ramp-up speed.",
        what_good_looks_like=(
            "Gives concrete hands-on examples, adjacent tool/domain transfer, and realistic ramp-up steps."
        ),
    )


def _build_claim_probe_question(number: int, claim: str) -> ScreeningQuestion:
    quoted = _short_quote(claim, 130)
    return ScreeningQuestion(
        number=number,
        target_type="project_claim",
        target_label="Resume Project Claim Verification",
        question=(
            f"On your resume you noted: \"{quoted}\". "
            "What was your specific individual contribution, what key trade-offs did you make, "
            "and how did you measure or verify that outcome?"
        ),
        rationale=(
            "Tests depth of ownership and execution rigor behind a prominent resume claim rather than taking bullets at face value."
        ),
        what_good_looks_like=(
            "Clearly distinguishes individual work from team work, explains baseline vs. outcome metrics, and cites real edge cases."
        ),
    )


def _build_depth_probe_question(number: int, matched: SkillMatch) -> ScreeningQuestion:
    ev_quote = _short_quote(matched.evidence_snippet or matched.jd_context or matched.skill, 100)
    return ScreeningQuestion(
        number=number,
        target_type="partial_skill",
        target_label=f"Core Requirement Depth Check: {matched.skill}",
        question=(
            f"Your resume highlights \"{ev_quote}\". "
            "What was the hardest constraint or failure mode you encountered here, and how did you resolve it?"
        ),
        rationale="Candidate aligns with this core JD requirement; probe real-world depth beyond surface familiarity.",
        what_good_looks_like="Gives specific root-cause troubleshooting details, ownership, and practical judgment.",
    )


def _next_unused_claim(
    project_claims: list[str],
    used_snippets: set[str],
) -> str | None:
    for claim in project_claims:
        norm = " ".join(claim.lower().split())
        if norm and not any(norm in used or used in norm for used in used_snippets):
            used_snippets.add(norm)
            return claim
    return None


def generate_local_questions(
    matched_skills: list[SkillMatch],
    missing_skills: list[SkillMatch],
    project_claims: list[str],
) -> list[ScreeningQuestion]:
    """Generate 3 targeted screening questions from gaps, matched depth, and resume claims."""
    questions: list[ScreeningQuestion] = []
    used_snippets: set[str] = set()
    sorted_missing = sorted(
        missing_skills,
        key=lambda s: (0 if s.importance == "required" else 1, s.skill.lower()),
    )
    missing_idx = 0
    depth_idx = 0

    def _add_next_gap_or_depth(q_num: int) -> bool:
        nonlocal missing_idx, depth_idx
        if missing_idx < len(sorted_missing):
            questions.append(_build_missing_skill_question(q_num, sorted_missing[missing_idx], matched_skills))
            missing_idx += 1
            return True
        if depth_idx < len(matched_skills):
            matched = matched_skills[depth_idx]
            depth_idx += 1
            snippet = matched.evidence_snippet or matched.jd_context or matched.skill
            used_snippets.add(" ".join(snippet.lower().split()))
            questions.append(_build_depth_probe_question(q_num, matched))
            return True
        return False

    # Q1 & Q2: Prioritize missing requirements, then matched requirement depth
    for _ in range(2):
        _add_next_gap_or_depth(len(questions) + 1)

    # Q3 (and any unfilled slots): Unquoted resume claim, then remaining gaps/depth, then generic
    while len(questions) < 3:
        q_num = len(questions) + 1
        claim = _next_unused_claim(project_claims, used_snippets)
        if claim:
            questions.append(_build_claim_probe_question(q_num, claim))
        elif not _add_next_gap_or_depth(q_num):
            questions.append(
                ScreeningQuestion(
                    number=q_num,
                    target_type="project_claim",
                    target_label="End-to-End Delivery & Problem Solving",
                    question=(
                        "Walk me through the most complex end-to-end initiative you have delivered recently — "
                        "from ambiguous requirements to final rollout — and one thing you would improve today."
                    ),
                    rationale="Evaluates ownership, pragmatism, and reflection when specific gaps or claims are sparse.",
                    what_good_looks_like="Clear problem framing, concrete personal ownership, and candid post-mortem insight.",
                )
            )

    return questions
