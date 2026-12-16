"""Optional free-tier LLM enrichment (Gemini / Groq) with strict no-key fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from backend.schemas import ScreeningQuestion, SkillMatch


def _extract_json_block(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def _build_prompt(
    jd_text: str,
    resume_text: str,
    matched_skills: list[SkillMatch],
    missing_skills: list[SkillMatch],
    project_claims: list[str],
) -> str:
    matched_list = ", ".join(s.skill for s in matched_skills[:12]) or "None detected"
    missing_list = ", ".join(f"{s.skill} ({s.importance})" for s in missing_skills[:10]) or "None detected"
    claims_block = "\n".join(f"- {c}" for c in project_claims[:4]) or "- No explicit bullet claims extracted"

    return (
        "You are assisting a technical recruiter preparing a 15-minute screening call.\n"
        "Use ONLY the provided Job Description, Resume, verified matched/missing skills, and claims.\n"
        "Do NOT invent skills or metrics not present in the resume.\n\n"
        f"Verified Matched Skills: {matched_list}\n"
        f"Verified Missing/Gap Skills: {missing_list}\n"
        f"Extracted Resume Claims:\n{claims_block}\n\n"
        "Job Description (excerpt):\n"
        f"{jd_text[:2200]}\n\n"
        "Resume (excerpt):\n"
        f"{resume_text[:2400]}\n\n"
        "Return valid JSON ONLY with key 'questions' containing a list of exactly 3 objects, each having:\n"
        "- 'target_type': one of 'missing_skill', 'partial_skill', 'project_claim'\n"
        "- 'target_label': short label (e.g. 'Missing Skill: Kubernetes' or 'Claim Probe: ...')\n"
        "- 'question': concise, specific screening question for the recruiter to ask\n"
        "- 'rationale': 1 short sentence explaining why this matters for the JD\n"
        "- 'what_good_looks_like': 1 short sentence describing a strong candidate answer\n"
    )


def _call_gemini_free(prompt: str, api_key: str) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 900},
    }
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _call_groq_free(prompt: str, api_key: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 900,
    }
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"]


def try_enhance_questions_with_llm(
    jd_text: str,
    resume_text: str,
    matched_skills: list[SkillMatch],
    missing_skills: list[SkillMatch],
    project_claims: list[str],
    gemini_api_key: str | None = None,
    groq_api_key: str | None = None,
) -> tuple[list[ScreeningQuestion] | None, str, str | None]:
    """
    Attempt optional free-tier LLM question generation.

    Returns (questions_or_none, engine_mode_label, warning_or_none).
    Always fails safely back to None so the local NLP engine takes over seamlessly.
    """
    gem_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    grq_key = (groq_api_key or os.getenv("GROQ_API_KEY") or "").strip()

    if not gem_key and not grq_key:
        return None, "Local NLP & Skill Engine (No-Key Mode)", None

    prompt = _build_prompt(jd_text, resume_text, matched_skills, missing_skills, project_claims)
    raw_output = ""
    provider = ""

    try:
        if gem_key:
            provider = "Gemini 2.5 Flash"
            raw_output = _call_gemini_free(prompt, gem_key)
        elif grq_key:
            provider = "Groq Llama-3.1-8B"
            raw_output = _call_groq_free(prompt, grq_key)
    except Exception as exc:
        return (
            None,
            "Local NLP & Skill Engine (LLM Fallback)",
            f"Optional {provider or 'LLM'} call failed ({type(exc).__name__}); used deterministic local engine instead.",
        )

    parsed = _extract_json_block(raw_output)
    raw_items = parsed.get("questions") if parsed else None
    if not isinstance(raw_items, list) or len(raw_items) < 3:
        return (
            None,
            "Local NLP & Skill Engine (LLM Fallback)",
            f"Optional {provider} response was not structured JSON; used deterministic local engine instead.",
        )

    validated: list[ScreeningQuestion] = []
    allowed_types = {"missing_skill", "partial_skill", "project_claim"}
    for idx, item in enumerate(raw_items[:3], start=1):
        if not isinstance(item, dict) or not item.get("question"):
            continue
        t_type = item.get("target_type", "missing_skill")
        if t_type not in allowed_types:
            t_type = "missing_skill"
        validated.append(
            ScreeningQuestion(
                number=idx,
                target_type=t_type,
                target_label=str(item.get("target_label") or f"Screening Focus #{idx}")[:90],
                question=str(item["question"]).strip(),
                rationale=str(item.get("rationale") or "Targeted based on JD vs Resume delta.").strip(),
                what_good_looks_like=str(
                    item.get("what_good_looks_like") or "Concrete, verifiable production example."
                ).strip(),
            )
        )

    if len(validated) != 3:
        return (
            None,
            "Local NLP & Skill Engine (LLM Fallback)",
            f"Optional {provider} returned incomplete questions; used deterministic local engine instead.",
        )

    return validated, f"Hybrid: Local Scoring + {provider} Questions", None
