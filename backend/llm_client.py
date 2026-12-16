"""Optional free-tier LLM enrichment (Gemini / Groq) with strict no-key fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any

from dotenv import dotenv_values
import httpx

from backend.schemas import ScreeningQuestion, SkillMatch


logger = logging.getLogger("resume_matcher.llm")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def _get_env_or_dotenv(name: str) -> str:
    return (
        os.getenv(name)
        or dotenv_values(Path(__file__).resolve().parent.parent / ".env").get(name)
        or ""
    ).strip()


@dataclass(frozen=True)
class LLMEnhancementResult:
    """Result from optional LLM end-to-end evaluation or screening-question enhancement."""

    questions: list[ScreeningQuestion] | None
    llm_score: float | None
    llm_rationale: str | None
    matched_skills: list[SkillMatch] | None
    missing_skills: list[SkillMatch] | None
    provider_label: str | None
    engine_mode: str
    warning: str | None = None


def _extract_json_block(raw_text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _build_end_to_end_prompt(jd_text: str, resume_text: str) -> str:
    return (
        "Evaluate the Resume against the Job Description using ONLY facts explicitly evidenced in the text. "
        "Never invent skills, employers, dates, or metrics.\n\n"
        f"Job Description:\n{jd_text.strip()}\n\n"
        f"Candidate Resume:\n{resume_text.strip()}\n\n"
        "Return valid JSON ONLY with keys:\n"
        "- overall_score: int 0-100 (weighted toward must-have requirements, hands-on depth, and domain fit)\n"
        "- fit_judgment: 2-3 sentence recruiter verdict citing strengths and critical gaps\n"
        "- matched_skills: [{skill, importance ('required'|'preferred'), evidence_snippet (verbatim resume quote), jd_context}]\n"
        "- missing_skills: [{skill, importance ('required'|'preferred'), jd_context}]\n"
        "- questions: exactly 3 screening objects [{target_type ('missing_skill'|'partial_skill'|'project_claim'), "
        "target_label, question, rationale, what_good_looks_like}]\n"
    )


def _call_gemini_free(prompt: str, api_key: str) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.8-flash:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": "LOW"},
        },
    }
    with httpx.Client(timeout=35.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    candidates = data.get("candidates") or []
    content = (candidates[0].get("content") or {}) if candidates else {}
    parts = content.get("parts") or []
    text_parts = [
        p.get("text", "")
        for p in parts
        if isinstance(p, dict) and p.get("text") and not p.get("thought")
    ]
    if not text_parts:
        text_parts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
    text = "\n".join(text_parts).strip()
    if not text:
        raise ValueError("Empty or safety-blocked Gemini response")
    return text


def _call_groq_free(prompt: str, api_key: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "reasoning_effort": "low",
        "max_completion_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    with httpx.Client(timeout=35.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    choices = data.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    text = message.get("content") or ""
    if not text:
        raise ValueError("Empty content in Groq response")
    return text


def _parse_questions(raw_items: Any) -> list[ScreeningQuestion] | None:
    if not isinstance(raw_items, list) or len(raw_items) < 3:
        return None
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
    return validated if len(validated) == 3 else None


def _normalize_importance(value: Any) -> str:
    return "preferred" if str(value or "").strip().lower() == "preferred" else "required"


def _parse_skill_lists(
    raw_matched: Any,
    raw_missing: Any,
) -> tuple[list[SkillMatch] | None, list[SkillMatch] | None]:
    if not isinstance(raw_matched, list) or not isinstance(raw_missing, list):
        return None, None

    seen: set[str] = set()

    def _collect(raw_items: list[Any], is_matched: bool) -> list[SkillMatch]:
        items: list[SkillMatch] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("skill") or "").strip()
            low = name.lower()
            if not name or low in seen:
                continue
            seen.add(low)
            ev = str(item.get("evidence_snippet") or "").strip()[:180] or None if is_matched else None
            ctx = str(item.get("jd_context") or "").strip()[:180] or None
            items.append(
                SkillMatch(
                    skill=name[:80],
                    importance=_normalize_importance(item.get("importance")),  # type: ignore[arg-type]
                    matched=is_matched,
                    evidence_snippet=ev,
                    jd_context=ctx,
                )
            )
        items.sort(key=lambda s: (0 if s.importance == "required" else 1, s.skill.lower()))
        return items

    matched = _collect(raw_matched, True)
    missing = _collect(raw_missing, False)
    if not matched and not missing:
        return None, None
    return matched, missing


def _parse_end_to_end_judgment(parsed: dict[str, Any]) -> tuple[float | None, str | None]:
    raw_score = parsed.get("overall_score")
    raw_judgment = parsed.get("fit_judgment")

    # Also accept nested {"scoring": {"score": ..., "rationale": ...}} if returned
    if raw_score is None and isinstance(parsed.get("scoring"), dict):
        raw_score = parsed["scoring"].get("score")
        raw_judgment = raw_judgment or parsed["scoring"].get("rationale")

    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        return None, None

    clamped = round(min(100.0, max(0.0, float(raw_score))), 1)
    judgment = str(raw_judgment or "").strip()
    if not judgment:
        judgment = "End-to-end fit evaluated by LLM against JD requirements and resume evidence."
    return clamped, judgment[:450]


def _local_fallback_result(engine_mode: str, warning: str | None = None) -> LLMEnhancementResult:
    return LLMEnhancementResult(
        questions=None,
        llm_score=None,
        llm_rationale=None,
        matched_skills=None,
        missing_skills=None,
        provider_label=None,
        engine_mode=engine_mode,
        warning=warning,
    )


def try_analyze_with_llm(
    jd_text: str,
    resume_text: str,
    gemini_api_key: str | None = None,
    groq_api_key: str | None = None,
) -> LLMEnhancementResult:
    """
    Attempt optional free-tier LLM end-to-end evaluation (skills, gaps, score, and questions).

    Tries configured cloud providers (Gemini -> Groq fallback) and falls back cleanly to
    deterministic local outputs on missing keys, network errors, or malformed responses.
    """
    gem_key = (gemini_api_key or _get_env_or_dotenv("GEMINI_API_KEY")).strip()
    grq_key = (groq_api_key or _get_env_or_dotenv("GROQ_API_KEY")).strip()
    logger.info("Keys detected -> gemini=%s, groq=%s", bool(gem_key), bool(grq_key))

    providers: list[tuple[str, Any, str]] = []
    if gem_key:
        providers.append(("Gemini 3.8 Flash", _call_gemini_free, gem_key))
    if grq_key:
        providers.append(("Groq GPT-OSS-120B", _call_groq_free, grq_key))

    if not providers:
        return _local_fallback_result("Local NLP & Skill Engine (No-Key Mode)")

    prompt = _build_end_to_end_prompt(jd_text, resume_text)

    prior_failures: list[str] = []
    for provider, caller, api_key in providers:
        t0 = time.monotonic()
        logger.info("Calling %s (prompt_chars=%d)...", provider, len(prompt))
        try:
            raw_output = caller(prompt, api_key)
        except httpx.HTTPStatusError as exc:
            elapsed = time.monotonic() - t0
            body_preview = (exc.response.text or "")[:300].replace("\n", " ")
            logger.warning("%s HTTP %s in %.2fs: %s", provider, exc.response.status_code, elapsed, body_preview)
            prior_failures.append(f"{provider} call failed (HTTP {exc.response.status_code})")
            continue
        except Exception as exc:
            elapsed = time.monotonic() - t0
            logger.warning("%s failed (%s) in %.2fs: %s", provider, type(exc).__name__, elapsed, exc)
            prior_failures.append(f"{provider} call failed ({type(exc).__name__})")
            continue

        elapsed = time.monotonic() - t0
        parsed = _extract_json_block(raw_output)
        if not parsed:
            logger.warning("%s non-JSON in %.2fs: %s", provider, elapsed, raw_output[:250].replace("\n", " "))
            prior_failures.append(f"{provider} response was not structured JSON")
            continue

        questions = _parse_questions(parsed.get("questions"))
        llm_score, llm_judgment = _parse_end_to_end_judgment(parsed)
        llm_matched, llm_missing = _parse_skill_lists(
            parsed.get("matched_skills"), parsed.get("missing_skills")
        )
        logger.info(
            "%s succeeded in %.2fs -> score=%s, matched=%s, missing=%s, questions=%s",
            provider,
            elapsed,
            llm_score,
            len(llm_matched) if llm_matched is not None else None,
            len(llm_missing) if llm_missing is not None else None,
            len(questions) if questions is not None else None,
        )

        if questions is None and llm_score is None and llm_matched is None:
            prior_failures.append(f"{provider} returned incomplete data")
            continue

        notes: list[str] = []
        if prior_failures:
            notes.append(f"{'; '.join(prior_failures)}; fell back to {provider}.")
        missing_parts = [
            label
            for label, absent in (
                ("score", llm_score is None),
                ("skills", llm_matched is None or llm_missing is None),
                ("questions", questions is None),
            )
            if absent
        ]
        if missing_parts:
            notes.append(f"{provider} omitted {', '.join(missing_parts)}; kept local deterministic fallback.")

        mode = (
            f"LLM End-to-End ({provider}) + Delta Guardrails"
            if llm_score is not None
            else f"Hybrid: Local Scoring + {provider} Questions"
        )
        return LLMEnhancementResult(
            questions=questions,
            llm_score=llm_score,
            llm_rationale=llm_judgment,
            matched_skills=llm_matched,
            missing_skills=llm_missing,
            provider_label=provider,
            engine_mode=mode,
            warning=" ".join(notes) if notes else None,
        )

    failure_summary = "; ".join(prior_failures) or "LLM call failed"
    return _local_fallback_result(
        "Local NLP & Skill Engine (LLM Fallback)",
        warning=f"{failure_summary}; used deterministic local engine instead.",
    )
