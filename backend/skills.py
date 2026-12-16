"""Dynamic JD requirement extraction and cosine-similarity matching (word + char_wb TF-IDF)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from backend.schemas import SkillMatch


PREFERRED_SECTION_RE = re.compile(
    r"\b(nice to have|preferred|bonus|good to have|plus|optional|desirable)\b",
    re.IGNORECASE,
)
REQUIRED_SECTION_RE = re.compile(
    r"\b(required|requirements|must have|qualifications|minimum|what you bring|who you are|core skills|skills|"
    r"responsibilit(?:y|ies)|what you(?:'ll| will) (?:do|bring|learn)|key duties)\b",
    re.IGNORECASE,
)
_NON_REQ_SECTION_RE = re.compile(
    r"^\s*(?:about\s+(?:the\s+)?(?:company|role|us)|position\s+overview|company\s+overview)\b",
    re.IGNORECASE,
)
_METADATA_LINE_RE = re.compile(
    r"^\s*(?:job\s+title|role|reports\s+to|department|location|salary|employment\s+type|work\s+mode)\s*:",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•\-*▪◦]|\d+[.)])\s+")
_LABEL_PREFIX_RE = re.compile(r"^[A-Za-z0-9 &/+()-]{2,32}:\s+")


@dataclass(frozen=True)
class ExtractedSkill:
    skill: str
    importance: str  # "required" | "preferred"
    context_line: str


def build_lexical_union(word_weight: float = 0.65, char_weight: float = 0.35) -> FeatureUnion:
    """Build a FeatureUnion combining word (1,2) and char_wb (3,5) TF-IDF."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_features=3000,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    max_features=4000,
                ),
            ),
        ],
        transformer_weights={"word": word_weight, "char": char_weight},
    )


def compute_cosine_scores(
    query_texts: list[str],
    target_texts: list[str],
    word_weight: float = 0.65,
    char_weight: float = 0.35,
) -> list[list[float]] | None:
    """Compute query x target cosine similarity matrix using blended word + char_wb TF-IDF."""
    if not query_texts or not target_texts:
        return None
    union = build_lexical_union(word_weight=word_weight, char_weight=char_weight)
    try:
        mat = union.fit_transform(query_texts + target_texts)
        return cosine_similarity(mat[: len(query_texts)], mat[len(query_texts) :]).tolist()
    except ValueError:
        return None


def merge_wrapped_lines(text: str, min_len: int = 15) -> list[str]:
    """Rejoin wrapped PDF lines into logical bullets/statements while dropping bare section headers."""
    merged: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        is_header = (stripped.isupper() and len(stripped) <= 40) or (
            stripped.endswith(":") and len(stripped.split()) <= 4
        )
        if is_header:
            continue

        is_bullet = bool(_BULLET_PREFIX_RE.match(raw))
        is_labeled = bool(_LABEL_PREFIX_RE.match(stripped))
        clean = stripped.strip(" \t•-*▪◦")

        if (
            merged
            and not is_bullet
            and not is_labeled
            and not re.search(r"[.!?]$", merged[-1])
            and "|" not in stripped
            and not re.search(r"\(\s*(?:19|20)\d{2}", stripped)
        ):
            merged[-1] = f"{merged[-1]} {clean}"
        else:
            merged.append(clean)

    return [line for line in merged if len(line) >= min_len]


def _format_requirement_label(line: str, max_len: int = 52) -> str:
    if ":" in line:
        head = line.split(":", 1)[0].strip()
        if 3 <= len(head) <= max_len:
            return head
    if len(line) <= max_len:
        return line.rstrip(".;,")
    cut = line[: max_len - 3].rsplit(" ", 1)[0].rstrip(".,;:")
    return (cut or line[: max_len - 3]) + "..."


def _append_requirement(
    extracted: list[ExtractedSkill],
    seen_labels: set[str],
    clean: str,
    default_importance: str,
) -> None:
    label = _format_requirement_label(clean)
    low = label.lower()
    if low in seen_labels:
        return
    seen_labels.add(low)
    importance = "preferred" if PREFERRED_SECTION_RE.search(clean) else default_importance
    extracted.append(ExtractedSkill(skill=label, importance=importance, context_line=clean[:180]))


def extract_jd_requirements(jd_text: str, max_items: int = 20) -> list[ExtractedSkill]:
    """Extract JD requirements/responsibilities dynamically with Required vs Preferred tags."""
    current_importance = "required"
    in_non_req_section = False
    in_req_section = False
    extracted: list[ExtractedSkill] = []
    seen_labels: set[str] = set()

    for raw_line in jd_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        is_header_like = len(stripped) <= 70 or stripped.endswith(":")
        if is_header_like:
            if _NON_REQ_SECTION_RE.search(stripped):
                in_non_req_section = True
                in_req_section = False
                continue
            if PREFERRED_SECTION_RE.search(stripped):
                in_non_req_section = False
                in_req_section = True
                current_importance = "preferred"
            elif REQUIRED_SECTION_RE.search(stripped):
                in_non_req_section = False
                in_req_section = True
                current_importance = "required"
            if stripped.endswith(":") and len(stripped.split()) <= 6:
                continue

        if in_non_req_section or _METADATA_LINE_RE.match(stripped):
            continue

        is_bullet = bool(_BULLET_PREFIX_RE.match(raw_line))
        clean = stripped.strip(" \t•-*▪◦")
        if len(clean) < 3 or (not is_bullet and not in_req_section):
            continue

        _append_requirement(extracted, seen_labels, clean, current_importance)
        if len(extracted) >= max_items:
            break

    # Fallback for prose-only JDs without bullet points or explicit section headers
    if not extracted:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", jd_text):
            clean = sentence.strip(" \t•-*▪◦")
            if len(clean) < 16 or _NON_REQ_SECTION_RE.search(clean) or _METADATA_LINE_RE.match(clean):
                continue
            _append_requirement(extracted, seen_labels, clean, "required")
            if len(extracted) >= max_items:
                break

    return extracted


def compare_skills(
    jd_text: str,
    resume_text: str,
    threshold: float = 0.100,
) -> tuple[list[SkillMatch], list[SkillMatch]]:
    """Compare JD requirements against resume lines using blended word + char_wb cosine similarity."""
    jd_reqs = extract_jd_requirements(jd_text)
    if not jd_reqs:
        return [], []

    resume_lines = merge_wrapped_lines(resume_text, min_len=15)
    sims = compute_cosine_scores([req.context_line for req in jd_reqs], resume_lines)

    matched: list[SkillMatch] = []
    missing: list[SkillMatch] = []
    for i, req in enumerate(jd_reqs):
        best_sim = 0.0
        best_line = ""
        if sims is not None:
            row = sims[i]
            best_idx = max(range(len(row)), key=row.__getitem__)
            best_sim = row[best_idx]
            best_line = resume_lines[best_idx]

        if best_sim >= threshold and best_line:
            matched.append(
                SkillMatch(
                    skill=req.skill,
                    importance=req.importance,  # type: ignore[arg-type]
                    matched=True,
                    evidence_snippet=best_line[:180] + ("..." if len(best_line) > 180 else ""),
                    jd_context=req.context_line,
                )
            )
        else:
            missing.append(
                SkillMatch(
                    skill=req.skill,
                    importance=req.importance,  # type: ignore[arg-type]
                    matched=False,
                    evidence_snippet=None,
                    jd_context=req.context_line,
                )
            )

    matched.sort(key=lambda s: (0 if s.importance == "required" else 1, s.skill.lower()))
    missing.sort(key=lambda s: (0 if s.importance == "required" else 1, s.skill.lower()))
    return matched, missing
