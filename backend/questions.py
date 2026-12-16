"""Local deterministic generator for 3 tailored screening questions (no API key required)."""

from __future__ import annotations

from backend.schemas import ScreeningQuestion, SkillMatch


_SKILL_DOMAIN_PROMPTS: dict[str, tuple[str, str]] = {
    "Kubernetes": (
        "Walk me through how you would package, deploy, and debug a failing pod or scaling bottleneck in Kubernetes for this role.",
        "Explains deployments/services, readiness probes, logs/events debugging, and resource limits clearly.",
    ),
    "Docker": (
        "How do you structure multi-stage Dockerfiles for lean production images, and how have you debugged container networking or dependency issues?",
        "Mentions multi-stage builds, layer caching, minimal base images, and concrete troubleshooting steps.",
    ),
    "PostgreSQL": (
        "Describe how you would diagnose a slow PostgreSQL query in production and decide between indexing, query rewrites, or schema changes.",
        "Discusses EXPLAIN ANALYZE, index trade-offs (B-tree/GIN), connection pooling, and migration safety.",
    ),
    "FastAPI": (
        "How do you structure validation, async vs sync endpoints, and error handling in a production FastAPI service?",
        "Covers Pydantic schemas, blocking-loop pitfalls, dependency injection, and structured HTTP errors.",
    ),
    "RAG": (
        "In a RAG pipeline, how do you evaluate retrieval quality separately from generation quality, and fix cases where the LLM hallucinates despite relevant docs?",
        "Separates chunking/embedding recall from prompt grounding, cites reranking, citations, or eval metrics.",
    ),
    "LLMs": (
        "Tell me about a production LLM feature you built or designed — how did you handle latency, prompt regressions, and structured output reliability?",
        "Mentions schema enforcement/tool calling, fallback/retry logic, eval sets, and cost/latency trade-offs.",
    ),
    "AI Agents": (
        "How do you constrain an agentic workflow so tool-calling loops remain safe, deterministic, and easy to debug when an external API fails?",
        "Covers step limits, schema validation, idempotency, human-in-the-loop checkpoints, and trace logging.",
    ),
    "AWS": (
        "Which AWS services have you operated end-to-end, and how do you handle IAM least-privilege, secrets, and cost surprises?",
        "Gives concrete service ownership (e.g., Lambda/ECS/S3/RDS), IAM roles vs static keys, and monitoring.",
    ),
    "CI/CD": (
        "What does your ideal CI/CD pipeline look like from PR to production, including automated tests and safe rollbacks?",
        "Describes automated lint/unit/integration gates, environment promotion, and fast rollback strategies.",
    ),
    "Terraform": (
        "How do you manage Terraform state safely across a team and avoid accidental destructive changes in production?",
        "Mentions remote state locking, plan review in CI, modules, and drift detection.",
    ),
    "React": (
        "How do you manage client state, API error states, and unnecessary re-renders in a data-heavy React application?",
        "Explains lifting/isolating state, memoization/query caching, and resilient loading/error boundaries.",
    ),
    "TypeScript": (
        "How do you enforce end-to-end type safety between backend API responses and frontend TypeScript consumers?",
        "Discusses shared schemas/OpenAPI codegen, runtime validation (Zod/Pydantic), and strict compiler settings.",
    ),
    "SQL": (
        "Walk me through a tricky SQL query you wrote involving window functions, CTEs, or performance tuning on large tables.",
        "Demonstrates comfort with aggregations, window functions, join cardinality, and query optimization.",
    ),
    "Pytest / Unit Testing": (
        "How do you test integrations or LLM/API components in pytest without making tests slow or brittle?",
        "Uses fixtures, monkeypatch/mocking at boundaries, and deterministic edge-case test cases.",
    ),
    "Customer / Stakeholder Engagement": (
        "Tell me about a time you translated an ambiguous customer or stakeholder problem into a working technical prototype under tight timelines.",
        "Shows discovery questioning, scoping an MVP, clear trade-offs, and iterative customer feedback.",
    ),
}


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
        f"You have experience with {', '.join(adjacent)}, though {missing_skill.skill} was not found on your resume. "
        if adjacent
        else f"{missing_skill.skill} is listed in the JD, though it was not found on your resume. "
    )

    custom_prompt, custom_good = _SKILL_DOMAIN_PROMPTS.get(
        missing_skill.skill,
        (
            f"Have you worked with {missing_skill.skill} (or an equivalent tool) in a project, and how quickly could you ramp up to use it for: \"{_short_quote(missing_skill.jd_context or 'this role requirement', 90)}\"?",
            f"Shows honest baseline familiarity with {missing_skill.skill} or clear conceptual transfer from adjacent tools.",
        ),
    )

    importance_tag = "Must-Have Gap" if missing_skill.importance == "required" else "Preferred Skill Gap"
    jd_hint = f" JD asks for: \"{_short_quote(missing_skill.jd_context, 95)}\"." if missing_skill.jd_context else ""

    return ScreeningQuestion(
        number=number,
        target_type="missing_skill",
        target_label=f"Missing {missing_skill.importance.title()} Skill: {missing_skill.skill}",
        question=f"{bridge}{custom_prompt}",
        rationale=f"{importance_tag} — verify practical exposure or ramp-up speed.{jd_hint}",
        what_good_looks_like=custom_good,
    )


def _build_claim_probe_question(
    number: int,
    claim: str,
    matched_skills: list[SkillMatch],
) -> ScreeningQuestion:
    quoted = _short_quote(claim, 130)
    return ScreeningQuestion(
        number=number,
        target_type="project_claim",
        target_label="Resume Project Claim Verification",
        question=(
            f"On your resume you noted: \"{quoted}\". "
            "What was your specific individual contribution, what architectural or tooling trade-offs did you make, "
            "and how did you measure or verify that outcome?"
        ),
        rationale=(
            "Tests depth of ownership and technical rigor behind a prominent resume claim rather than taking bullets at face value."
        ),
        what_good_looks_like=(
            "Clearly distinguishes personal work from team work, explains baseline vs after-state metrics, and cites real failure modes."
        ),
    )


def _build_depth_probe_question(number: int, matched: SkillMatch) -> ScreeningQuestion:
    custom_prompt, custom_good = _SKILL_DOMAIN_PROMPTS.get(
        matched.skill,
        (
            f"Your resume highlights {matched.skill} (\"{ _short_quote(matched.evidence_snippet or '', 80) }\"). "
            f"What was the hardest production bug or scaling constraint you faced using {matched.skill}, and how did you resolve it?",
            f"Gives specific root-cause debugging details and architectural judgment in {matched.skill}.",
        ),
    )
    return ScreeningQuestion(
        number=number,
        target_type="partial_skill",
        target_label=f"Core Skill Depth Check: {matched.skill}",
        question=custom_prompt,
        rationale="Candidate lists this core JD skill; probe real-world depth beyond keyword familiarity.",
        what_good_looks_like=custom_good,
    )


def generate_local_questions(
    matched_skills: list[SkillMatch],
    missing_skills: list[SkillMatch],
    project_claims: list[str],
) -> list[ScreeningQuestion]:
    """Generate exactly 3 targeted screening questions from gaps and resume claims."""
    questions: list[ScreeningQuestion] = []

    # Prioritize required missing skills before preferred missing skills
    sorted_missing = sorted(
        missing_skills,
        key=lambda s: (0 if s.importance == "required" else 1, s.skill.lower()),
    )

    # Q1: Top missing skill (or depth check if 0 missing skills)
    if sorted_missing:
        questions.append(_build_missing_skill_question(1, sorted_missing[0], matched_skills))
    elif matched_skills:
        questions.append(_build_depth_probe_question(1, matched_skills[0]))

    # Q2: Second missing skill (if available), otherwise depth check on a matched required skill
    if len(sorted_missing) >= 2:
        questions.append(_build_missing_skill_question(2, sorted_missing[1], matched_skills))
    elif len(matched_skills) >= 2:
        questions.append(_build_depth_probe_question(2, matched_skills[1]))
    elif matched_skills:
        questions.append(_build_depth_probe_question(2, matched_skills[0]))

    # Q3: Specific resume project claim (or fallback to 3rd missing/matched skill)
    if project_claims:
        questions.append(_build_claim_probe_question(3, project_claims[0], matched_skills))
    elif len(sorted_missing) >= 3:
        questions.append(_build_missing_skill_question(3, sorted_missing[2], matched_skills))
    elif len(matched_skills) >= 3:
        questions.append(_build_depth_probe_question(3, matched_skills[2]))

    # Guarantee 3 questions even on sparse inputs
    fallback_idx = 1
    while len(questions) < 3:
        q_num = len(questions) + 1
        if fallback_idx < len(project_claims):
            questions.append(_build_claim_probe_question(q_num, project_claims[fallback_idx], matched_skills))
            fallback_idx += 1
        else:
            questions.append(
                ScreeningQuestion(
                    number=q_num,
                    target_type="project_claim",
                    target_label="End-to-End Delivery & Problem Solving",
                    question=(
                        "Walk me through the most complex end-to-end project you have shipped recently — "
                        "from ambiguous requirements to deployment — and one thing you would redesign today."
                    ),
                    rationale="Evaluates system ownership, pragmatism, and reflection when specific gaps/claims are sparse.",
                    what_good_looks_like="Clear problem framing, concrete technical ownership, and candid post-mortem insight.",
                )
            )

    return questions[:3]
