"""Filesystem persistence for extracted resume text, JD text, and match reports."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from backend.schemas import MatchReport, SavedArtifacts


DEFAULT_STORAGE_DIRNAME = "saved_inputs"


def get_project_root() -> Path:
    """Return the repository root directory (parent of backend/)."""
    return Path(__file__).resolve().parent.parent


def _slugify(value: str, max_len: int = 32) -> str:
    stem = Path(value or "resume").stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return (slug[:max_len] or "resume").strip("-")


def resolve_artifact_path(path_str: str) -> Path:
    """Resolve an artifact path, anchoring relative paths to the project root."""
    path = Path(path_str)
    return path if path.is_absolute() else get_project_root() / path


def _format_artifact_path(path: Path, is_default_root: bool) -> str:
    """Return relative project path for default root storage to avoid exposing local user paths."""
    if is_default_root:
        try:
            return path.relative_to(get_project_root()).as_posix()
        except ValueError:
            pass
    return str(path)


def save_inputs_to_folder(
    resume_text: str,
    jd_text: str,
    resume_filename: str = "resume.txt",
    base_dir: Path | None = None,
) -> SavedArtifacts:
    """
    Save extracted resume text and JD text inside a folder at project root.

    Creates both:
    - saved_inputs/latest/resume.txt & jd.txt (for easy inspection / context loading)
    - saved_inputs/runs/<timestamp>_<slug>/resume.txt & jd.txt (for audit history)
    """
    is_default_root = base_dir is None
    root = base_dir if base_dir is not None else get_project_root() / DEFAULT_STORAGE_DIRNAME
    latest_dir = root / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:20]
    run_id = f"{timestamp}_{_slugify(resume_filename)}"
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    run_resume_path = run_dir / "resume.txt"
    run_jd_path = run_dir / "jd.txt"
    run_report_path = run_dir / "report.json"

    latest_resume_path = latest_dir / "resume.txt"
    latest_jd_path = latest_dir / "jd.txt"

    run_resume_path.write_text(resume_text, encoding="utf-8")
    run_jd_path.write_text(jd_text, encoding="utf-8")
    latest_resume_path.write_text(resume_text, encoding="utf-8")
    latest_jd_path.write_text(jd_text, encoding="utf-8")

    return SavedArtifacts(
        run_id=run_id,
        run_dir=_format_artifact_path(run_dir, is_default_root),
        resume_txt_path=_format_artifact_path(run_resume_path, is_default_root),
        jd_txt_path=_format_artifact_path(run_jd_path, is_default_root),
        report_json_path=_format_artifact_path(run_report_path, is_default_root),
        latest_resume_path=_format_artifact_path(latest_resume_path, is_default_root),
        latest_jd_path=_format_artifact_path(latest_jd_path, is_default_root),
    )


def save_report_json(report: MatchReport) -> None:
    """Persist the completed MatchReport JSON alongside the saved resume & JD text."""
    if not report.saved_artifacts:
        return
    report_path = resolve_artifact_path(report.saved_artifacts.report_json_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def read_saved_pair(artifacts: SavedArtifacts) -> tuple[str, str]:
    """Read back the saved resume.txt and jd.txt from disk for downstream scoring."""
    resume_text = resolve_artifact_path(artifacts.resume_txt_path).read_text(encoding="utf-8")
    jd_text = resolve_artifact_path(artifacts.jd_txt_path).read_text(encoding="utf-8")
    return resume_text, jd_text
