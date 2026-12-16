"""Skill taxonomy, alias normalization, JD requirement parsing, and resume evidence extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.schemas import SkillMatch


# Canonical skill -> tuple of aliases/patterns (case-insensitive unless noted)
SKILL_TAXONOMY: dict[str, tuple[str, ...]] = {
    # Programming Languages
    "Python": ("python", "python3", "py3"),
    "JavaScript": ("javascript", "js", "ecmascript", "es6"),
    "TypeScript": ("typescript", "ts"),
    "Java": ("java",),
    "C++": ("c++", "cpp"),
    "C#": ("c#", "c-sharp", "csharp"),
    "Go": ("golang", "go language"),
    "Rust": ("rust", "rustlang"),
    "SQL": ("sql", "t-sql", "pl/sql"),
    "Bash / Shell": ("bash", "shell scripting", "zsh", "powershell"),
    # Web & Backend Frameworks
    "FastAPI": ("fastapi",),
    "Django": ("django", "drf"),
    "Flask": ("flask",),
    "Streamlit": ("streamlit",),
    "React": ("react", "reactjs", "react.js"),
    "Next.js": ("nextjs", "next.js"),
    "Node.js": ("node.js", "nodejs", "express.js", "expressjs"),
    "REST APIs": ("rest api", "rest apis", "restful", "restful api", "restful apis"),
    "GraphQL": ("graphql",),
    "Microservices": ("microservices", "microservice architecture"),
    "WebSockets": ("websockets", "websocket"),
    # AI / ML / Data Science
    "LLMs": ("llm", "llms", "large language model", "large language models", "genai", "generative ai"),
    "RAG": ("rag", "retrieval-augmented generation", "retrieval augmented generation"),
    "Prompt Engineering": ("prompt engineering", "prompt design", "few-shot prompting"),
    "AI Agents": ("ai agents", "agentic", "ai agent", "tool calling", "function calling"),
    "LangChain": ("langchain", "langgraph"),
    "LlamaIndex": ("llamaindex",),
    "OpenAI API": ("openai", "openai api", "gpt-4", "gpt-4o"),
    "Gemini API": ("gemini api", "google gemini", "vertex ai"),
    "Hugging Face": ("hugging face", "huggingface", "transformers"),
    "PyTorch": ("pytorch", "torch"),
    "TensorFlow": ("tensorflow", "keras"),
    "Scikit-learn": ("scikit-learn", "sklearn"),
    "NLP": ("nlp", "natural language processing", "spacy", "nltk", "tf-idf"),
    "Embeddings / Vector DB": (
        "embeddings",
        "vector database",
        "vector db",
        "pinecone",
        "weaviate",
        "qdrant",
        "chromadb",
        "chroma",
        "faiss",
        "pgvector",
    ),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "Machine Learning": ("machine learning", "ml pipelines", "supervised learning"),
    # Data Engineering & Databases
    "PostgreSQL": ("postgresql", "postgres", "psql"),
    "MySQL": ("mysql",),
    "MongoDB": ("mongodb", "mongo"),
    "Redis": ("redis",),
    "Snowflake": ("snowflake",),
    "BigQuery": ("bigquery",),
    "Apache Spark": ("spark", "pyspark", "apache spark"),
    "Kafka": ("kafka", "apache kafka"),
    "Airflow": ("airflow", "apache airflow"),
    "dbt": ("dbt", "data build tool"),
    "ETL / Data Pipelines": ("etl", "elt", "data pipelines", "data pipeline"),
    # Cloud, DevOps & Infrastructure
    "AWS": ("aws", "amazon web services", "ec2", "s3", "lambda", "ecs", "eks"),
    "GCP": ("gcp", "google cloud", "google cloud platform", "cloud run"),
    "Azure": ("azure", "microsoft azure"),
    "Docker": ("docker", "containerization", "containers"),
    "Kubernetes": ("kubernetes", "k8s"),
    "Terraform": ("terraform", "iac", "infrastructure as code"),
    "CI/CD": ("ci/cd", "cicd", "github actions", "gitlab ci", "jenkins"),
    "Linux": ("linux", "ubuntu", "debian"),
    "Git": ("git", "github", "gitlab", "bitbucket"),
    # Testing, Observability & Security
    "Pytest / Unit Testing": ("pytest", "unit testing", "unittest", "automated testing", "tdd"),
    "Playwright / E2E Testing": ("playwright", "selenium", "cypress", "e2e testing"),
    "Observability / Monitoring": (
        "observability",
        "prometheus",
        "grafana",
        "datadog",
        "opentelemetry",
        "sentry",
    ),
    "OAuth / Auth": ("oauth", "oauth2", "jwt", "sso", "rbac", "saml"),
    # Product, Delivery & Forward-Deployed / Customer Skills
    "System Design": ("system design", "distributed systems", "architecture design"),
    "API Integration": ("api integration", "third-party apis", "webhooks", "integrations"),
    "Customer / Stakeholder Engagement": (
        "customer-facing",
        "customer facing",
        "stakeholder management",
        "client-facing",
        "enterprise customers",
        "forward deployed",
        "solutions engineering",
    ),
    "Technical Documentation": ("technical documentation", "architecture docs", "runbooks", "rfc"),
    "Agile / Scrum": ("agile", "scrum", "kanban", "jira"),
    "Data Visualization": ("tableau", "power bi", "looker", "plotly", "altair", "matplotlib"),
    "Excel / Spreadsheets": ("excel", "google sheets", "vlookup", "pivot tables"),
    "HTML / CSS": ("html", "css", "tailwind", "bootstrap"),
}

# Case-sensitive short tokens that would otherwise collide with English words
CASE_SENSITIVE_PATTERNS: dict[str, tuple[str, ...]] = {
    "Go": (r"\bGo\b",),
    "R": (r"\bR\b(?=\s*(?:,|/|programming|studio|shiny|python|sql))", r"\bRStudio\b"),
    "C": (r"\bC\b(?=\s*(?:,|/|programming|\+\+|embedded|linux))",),
}

PREFERRED_SECTION_RE = re.compile(
    r"\b(nice to have|preferred|bonus|good to have|plus|optional|desirable)\b",
    re.IGNORECASE,
)
REQUIRED_SECTION_RE = re.compile(
    r"\b(required|requirements|must have|qualifications|minimum|what you bring|who you are|core skills|skills)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedSkill:
    skill: str
    importance: str  # "required" | "preferred"
    context_line: str


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias)
    # Allow flexible whitespace/hyphens inside multi-word aliases
    escaped = escaped.replace(r"\ ", r"[\s-]+")
    # Block word/symbol joins on both sides, and block domain/file extensions like `.js` or `.sql`
    # while still allowing sentence-ending periods like "Python and SQL."
    return re.compile(
        rf"(?<![A-Za-z0-9_+#.]){escaped}(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_])",
        re.IGNORECASE,
    )


_COMPILED_TAXONOMY: dict[str, list[re.Pattern[str]]] = {
    skill: [_compile_alias_pattern(alias) for alias in aliases]
    for skill, aliases in SKILL_TAXONOMY.items()
}
for _skill, _raw_patterns in CASE_SENSITIVE_PATTERNS.items():
    _COMPILED_TAXONOMY.setdefault(_skill, []).extend(re.compile(p) for p in _raw_patterns)


def _find_matching_line(text: str, patterns: list[re.Pattern[str]]) -> str | None:
    """Return the first meaningful line in text matching any of the compiled patterns."""
    for raw_line in text.splitlines():
        line = raw_line.strip(" \t•-*▪◦")
        if not line:
            continue
        for pat in patterns:
            if pat.search(line):
                return line[:180] + ("..." if len(line) > 180 else "")
    # Fallback across full text in case a phrase wraps across a line break
    joined = re.sub(r"\s+", " ", text)
    for pat in patterns:
        m = pat.search(joined)
        if m:
            start = max(0, m.start() - 55)
            end = min(len(joined), m.end() + 85)
            snippet = joined[start:end].strip()
            return ("..." if start > 0 else "") + snippet + ("..." if end < len(joined) else "")
    return None


def extract_jd_skills(jd_text: str) -> list[ExtractedSkill]:
    """Extract canonical skills from a Job Description with Required vs Preferred tags."""
    current_importance = "required"
    seen: dict[str, ExtractedSkill] = {}

    lines = jd_text.splitlines()
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        # Detect section headers or inline preference cues
        is_header_like = len(line) <= 70 or line.endswith(":")
        if is_header_like and PREFERRED_SECTION_RE.search(line):
            current_importance = "preferred"
        elif is_header_like and REQUIRED_SECTION_RE.search(line):
            current_importance = "required"

        line_importance = "preferred" if PREFERRED_SECTION_RE.search(line) else current_importance

        for skill, patterns in _COMPILED_TAXONOMY.items():
            for pat in patterns:
                if pat.search(line):
                    clean_ctx = line.strip(" \t•-*▪◦")[:180]
                    if skill not in seen:
                        seen[skill] = ExtractedSkill(
                            skill=skill,
                            importance=line_importance,
                            context_line=clean_ctx,
                        )
                    elif seen[skill].importance == "preferred" and line_importance == "required":
                        # Required overrides preferred if mentioned in both sections
                        seen[skill] = ExtractedSkill(
                            skill=skill,
                            importance="required",
                            context_line=clean_ctx,
                        )
                    break

    # Sort required first, then alphabetical
    return sorted(seen.values(), key=lambda s: (0 if s.importance == "required" else 1, s.skill.lower()))


def extract_resume_skills(resume_text: str) -> dict[str, str]:
    """Return {canonical_skill: evidence_snippet} for all recognized skills in resume."""
    found: dict[str, str] = {}
    for skill, patterns in _COMPILED_TAXONOMY.items():
        snippet = _find_matching_line(resume_text, patterns)
        if snippet is not None:
            found[skill] = snippet
    return found


def _same_or_alternative_satisfied(
    req: ExtractedSkill,
    all_jd_skills: list[ExtractedSkill],
    resume_skills: dict[str, str],
) -> bool:
    """Return True if another skill on the same 'X or Y' JD line is already matched."""
    ctx_lower = req.context_line.lower()
    if " or " not in ctx_lower and "/" not in ctx_lower:
        return False
    for other in all_jd_skills:
        if other.skill == req.skill:
            continue
        if other.context_line == req.context_line and other.skill in resume_skills:
            # Check if the JD line actually joins alternatives with 'or' / '/'
            if re.search(r"\bor\b|/", ctx_lower):
                return True
    return False


def compare_skills(jd_text: str, resume_text: str) -> tuple[list[SkillMatch], list[SkillMatch]]:
    """Compare JD requirements against resume evidence -> (matched_skills, missing_skills)."""
    jd_skills = extract_jd_skills(jd_text)
    resume_skills = extract_resume_skills(resume_text)

    matched: list[SkillMatch] = []
    missing: list[SkillMatch] = []

    for req in jd_skills:
        evidence = resume_skills.get(req.skill)
        if evidence is not None:
            matched.append(
                SkillMatch(
                    skill=req.skill,
                    importance=req.importance,  # type: ignore[arg-type]
                    matched=True,
                    evidence_snippet=evidence,
                    jd_context=req.context_line,
                )
            )
        else:
            effective_importance = req.importance
            if effective_importance == "required" and _same_or_alternative_satisfied(
                req, jd_skills, resume_skills
            ):
                effective_importance = "preferred"

            missing.append(
                SkillMatch(
                    skill=req.skill,
                    importance=effective_importance,  # type: ignore[arg-type]
                    matched=False,
                    evidence_snippet=None,
                    jd_context=req.context_line,
                )
            )

    missing.sort(key=lambda s: (0 if s.importance == "required" else 1, s.skill.lower()))
    return matched, missing
