"""Streamlit frontend for the Resume vs. Job Description Matcher."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from backend.exporter import format_five_line_text, format_full_markdown
from backend.schemas import MatchReport, ParsedDocument
from backend.service import analyze_resume_against_jd
from backend.storage import resolve_artifact_path


ROOT_DIR = Path(__file__).resolve().parent
TEST_DATA_DIR = ROOT_DIR / "test_data"


st.set_page_config(
    page_title="Resume vs. JD Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .verdict-card {
            padding: 1.15rem 1.35rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.28);
            background: rgba(128, 128, 128, 0.06);
            margin-bottom: 1rem;
        }
        .pill {
            display: inline-block;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
        .pill-green {
            background: rgba(22, 163, 74, 0.15);
            color: #15803d;
            border: 1px solid rgba(22, 163, 74, 0.35);
        }
        .pill-red {
            background: rgba(220, 38, 38, 0.14);
            color: #b91c1c;
            border: 1px solid rgba(220, 38, 38, 0.35);
        }
        .pill-amber {
            background: rgba(217, 119, 6, 0.15);
            color: #b45309;
            border: 1px solid rgba(217, 119, 6, 0.35);
        }
        .pill-blue {
            background: rgba(37, 99, 235, 0.14);
            color: #1d4ed8;
            border: 1px solid rgba(37, 99, 235, 0.35);
        }
        .evidence-box {
            font-size: 0.84rem;
            opacity: 0.88;
            padding: 0.35rem 0.65rem;
            border-left: 3px solid rgba(128, 128, 128, 0.45);
            margin: 0.2rem 0 0.65rem 0.2rem;
        }
        .question-card {
            padding: 1rem 1.15rem;
            border-radius: 10px;
            border: 1px solid rgba(128, 128, 128, 0.26);
            background: rgba(128, 128, 128, 0.04);
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _list_sample_files() -> tuple[list[Path], list[Path]]:
    if not TEST_DATA_DIR.exists():
        return [], []
    jds = sorted(TEST_DATA_DIR.glob("jd_*.txt"))
    resumes = sorted(
        p for p in TEST_DATA_DIR.iterdir()
        if p.is_file() and (p.name.startswith("resume_") or p.name.startswith("edge_"))
    )
    return jds, resumes


def _apply_sample_jd(selected_jd: str) -> None:
    if selected_jd != "(None)":
        jd_path = TEST_DATA_DIR / selected_jd
        st.session_state["jd_text_area"] = jd_path.read_text(encoding="utf-8", errors="replace")


def _apply_sample_resume(selected_resume: str) -> None:
    if selected_resume != "(None)":
        res_path = TEST_DATA_DIR / selected_resume
        st.session_state["sample_resume_bytes"] = res_path.read_bytes()
        st.session_state["sample_resume_name"] = res_path.name
        # Reset file_uploader widget so an old uploaded file cannot wipe the newly selected sample
        st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    else:
        st.session_state.pop("sample_resume_bytes", None)
        st.session_state.pop("sample_resume_name", None)


def _on_sample_jd_change() -> None:
    _apply_sample_jd(st.session_state.get("sample_jd_select", "(None)"))


def _on_sample_resume_change() -> None:
    _apply_sample_resume(st.session_state.get("sample_resume_select", "(None)"))


def _render_sidebar() -> tuple[str, str]:
    st.sidebar.header("⚙️ Engine & Test Presets")
    st.sidebar.caption(
        "Runs **out of the box with zero API keys** using local skill taxonomy, "
        "TF-IDF similarity, and claim-aware question logic."
    )

    with st.sidebar.expander("🔑 Optional Free-Tier LLM Key", expanded=False):
        st.caption(
            "Leave blank to run 100% locally. Add a free-tier Gemini or Groq key "
            "to let the LLM judge the match end-to-end (skills, gaps, score & questions)."
        )
        gemini_key = st.text_input("Gemini API Key (optional)", type="password", key="gemini_key_input")
        groq_key = st.text_input("Groq API Key (optional)", type="password", key="groq_key_input")

    st.sidebar.divider()
    st.sidebar.subheader("🧪 Quick-Load Sample / Edge Case")
    jd_files, resume_files = _list_sample_files()

    if jd_files or resume_files:
        selected_jd = st.sidebar.selectbox(
            "Sample Job Description",
            options=["(None)"] + [p.name for p in jd_files],
            key="sample_jd_select",
            on_change=_on_sample_jd_change,
        )
        selected_resume = st.sidebar.selectbox(
            "Sample Resume / Edge Case",
            options=["(None)"] + [p.name for p in resume_files],
            key="sample_resume_select",
            on_change=_on_sample_resume_change,
        )
        if st.sidebar.button("Load Selected Sample(s)", use_container_width=True):
            _apply_sample_jd(selected_jd)
            _apply_sample_resume(selected_resume)
            st.toast("Loaded sample data into workspace!", icon="✅")
    else:
        st.sidebar.info("No `test_data/` files found yet.")

    st.sidebar.divider()
    st.sidebar.markdown(
        "**How it works:**\n"
        "1. Upload a Resume (`.pdf`, `.txt`, `.md`).\n"
        "2. Paste the target Job Description.\n"
        "3. Click **Search** — inputs are saved to `saved_inputs/` in root and scored transparently."
    )

    return gemini_key, groq_key


def _render_error_state(resume_doc: ParsedDocument | None, error_msg: str) -> None:
    st.error(f"**Could not complete match:** {error_msg}", icon="🚫")
    if resume_doc is not None and not resume_doc.ok:
        with st.expander("Ingestion Diagnostic Details", expanded=True):
            st.write(
                {
                    "filename": resume_doc.filename,
                    "detected_status": resume_doc.status,
                    "file_type": resume_doc.file_type,
                    "parser_attempted": resume_doc.parser_used or "none",
                    "page_count": resume_doc.page_count,
                    "extracted_words": resume_doc.word_count,
                }
            )
            st.info(
                "Tip: Try uploading a text-selectable PDF or `.txt`/`.md` file. "
                "Empty, encrypted, malformed, and image-only scanned PDFs are rejected safely without crashing."
            )


def _display_relative_path(raw_path: str) -> str:
    """Format stored paths relative to the workspace root so personal OS paths are never shown."""
    path = Path(raw_path)
    if path.is_absolute():
        try:
            return path.relative_to(ROOT_DIR).as_posix()
        except ValueError:
            return path.name
    return path.as_posix()


def _render_report(report: MatchReport) -> None:
    st.divider()
    st.subheader("📊 Match Result & Screening Brief")

    for warn in report.warnings:
        st.warning(warn, icon="⚠️")

    # 1. Verdict Banner + KPI Strip
    score = report.overall_score
    if score >= 75:
        tier_class = "pill-green"
    elif score >= 50:
        tier_class = "pill-amber"
    else:
        tier_class = "pill-red"

    st.markdown(
        f"""
        <div class="verdict-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <span style="font-size:0.85rem; text-transform:uppercase; letter-spacing:0.05em; opacity:0.75;">
                        Candidate Evaluation · {report.resume_doc.filename}
                    </span>
                    <h2 style="margin:0.15rem 0 0.25rem 0;">{score}% Overall Match</h2>
                </div>
                <div>
                    <span class="pill {tier_class}">{report.fit_tier}</span>
                    <span class="pill pill-blue">{report.engine_mode}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(score / 100.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Overall Match Score", f"{score}%")
    k2.metric(
        "Required Skills Met",
        f"{report.required_matched_count} / {report.required_total_count}",
    )
    req_gaps_count = sum(1 for s in report.missing_skills if s.importance == "required")
    pref_gaps_count = sum(1 for s in report.missing_skills if s.importance == "preferred")
    k3.metric("Missing Skills", f"{req_gaps_count} req · {pref_gaps_count} pref")
    k4.metric(
        "Parsed Resume",
        f"{report.resume_doc.word_count} words",
        delta=f"{report.resume_doc.page_count} pg · {report.resume_doc.parser_used}",
        delta_color="off",
    )

    # 2. Crisp 5-Line Recruiter Summary & Exports
    st.markdown("### 📋 Crisp 5-Line Recruiter Summary")
    summary_text = format_five_line_text(report.five_line_summary)
    st.code(summary_text, language="text")

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "⬇️ Download 5-Line Summary (.txt)",
            data=summary_text,
            file_name=f"summary_{Path(report.resume_doc.filename).stem}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "⬇️ Download Full Brief (.md)",
            data=format_full_markdown(report),
            file_name=f"match_brief_{Path(report.resume_doc.filename).stem}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            "⬇️ Download Structured Report (.json)",
            data=json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
            file_name=f"match_report_{Path(report.resume_doc.filename).stem}.json",
            mime="application/json",
            use_container_width=True,
        )

    # 3. Matched Skills vs. Missing / Gap Skills
    st.markdown("### 🧩 Exact Skill Match vs. Gap Breakdown")
    col_match, col_miss = st.columns(2)

    with col_match:
        st.markdown(f"#### ✅ Matched Skills ({len(report.matched_skills)})")
        if not report.matched_skills:
            st.info("No standardized JD skills were matched in the resume.")
        else:
            for item in report.matched_skills:
                imp_badge = "Required" if item.importance == "required" else "Preferred"
                st.markdown(
                    f'<span class="pill pill-green">{item.skill}</span>'
                    f'<span class="pill pill-blue">{imp_badge}</span>',
                    unsafe_allow_html=True,
                )
                if item.evidence_snippet:
                    st.markdown(
                        f'<div class="evidence-box"><b>Resume evidence:</b> {item.evidence_snippet}</div>',
                        unsafe_allow_html=True,
                    )

    with col_miss:
        st.markdown(f"#### ❌ Missing / Gap Skills ({len(report.missing_skills)})")
        if not report.missing_skills:
            st.success("Zero skill gaps detected against the extracted JD requirements!")
        else:
            for item in report.missing_skills:
                is_req = item.importance == "required"
                pill_cls = "pill-red" if is_req else "pill-amber"
                imp_label = "Must-Have Gap" if is_req else "Nice-to-Have Gap"
                st.markdown(
                    f'<span class="pill {pill_cls}">{item.skill}</span>'
                    f'<span class="pill {pill_cls}">{imp_label}</span>',
                    unsafe_allow_html=True,
                )
                if item.jd_context:
                    st.markdown(
                        f'<div class="evidence-box"><b>JD requirement:</b> {item.jd_context}</div>',
                        unsafe_allow_html=True,
                    )

    # 4. 3 Tailored Screening Questions
    st.markdown("### 🎙️ 3 Tailored Screening Questions")
    for q in report.screening_questions:
        badge_cls = "pill-red" if q.target_type == "missing_skill" else "pill-blue"
        st.markdown(
            f"""
            <div class="question-card">
                <div style="margin-bottom:0.4rem;">
                    <b>Question {q.number}</b> &nbsp;
                    <span class="pill {badge_cls}">{q.target_label}</span>
                </div>
                <p style="font-size:1.02rem; font-weight:500; margin:0.35rem 0 0.5rem 0;">
                    "{q.question}"
                </p>
                <div style="font-size:0.86rem; opacity:0.88;">
                    <b>Why ask:</b> {q.rationale}<br/>
                    <b>What good looks like:</b> {q.what_good_looks_like}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 5. Scoring Transparency & Saved Artifacts ("Delta Solutioning")
    with st.expander("🔍 Scoring Transparency & Formula Breakdown", expanded=True):
        for comp in report.score_breakdown:
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"**{comp.name}** — {comp.explanation}")
                st.progress(min(1.0, max(0.0, comp.raw_score / 100.0)))
            with c2:
                st.metric(
                    label=f"Weight {int(comp.weight * 100)}%",
                    value=f"{comp.weighted_points:.1f} pts",
                    delta=f"Raw {comp.raw_score:.1f}/100",
                    delta_color="off",
                )

        exp = report.experience_summary
        st.caption(
            f"Experience signals: {exp.get('resume_years_note', 'N/A')} · "
            f"JD years requested: {exp.get('jd_years_requested') or 'Not specified'} · "
            f"Extracted project claims: {exp.get('project_claims_count', 0)}"
        )
        if report.project_claims:
            st.markdown("**Extracted Resume Claims Used for Grounding:**")
            for claim in report.project_claims[:5]:
                st.markdown(f"- {claim}")

    if report.saved_artifacts:
        with st.expander("📁 Saved Context Files (Root Folder `saved_inputs/`)", expanded=False):
            art = report.saved_artifacts
            st.success(f"Saved run `{art.run_id}` to disk and scored from saved context.")
            st.code(
                f"Latest Resume Text : {_display_relative_path(art.latest_resume_path)}\n"
                f"Latest JD Text     : {_display_relative_path(art.latest_jd_path)}\n"
                f"Run Resume Text    : {_display_relative_path(art.resume_txt_path)}\n"
                f"Run JD Text        : {_display_relative_path(art.jd_txt_path)}\n"
                f"Run JSON Report    : {_display_relative_path(art.report_json_path)}",
                language="text",
            )
            t1, t2 = st.columns(2)
            with t1:
                st.text_area(
                    "Saved Resume Text (`resume.txt`)",
                    value=report.resume_doc.text,
                    height=220,
                    disabled=True,
                )
            with t2:
                jd_saved = resolve_artifact_path(art.jd_txt_path).read_text(encoding="utf-8")
                st.text_area(
                    "Saved JD Text (`jd.txt`)",
                    value=jd_saved,
                    height=220,
                    disabled=True,
                )


def main() -> None:
    _inject_styles()
    gemini_key, groq_key = _render_sidebar()

    st.title("🎯 Resume vs. Job Description Matcher")
    st.caption(
        "Upload a candidate's Resume and paste the Job Description. "
        "Clicking **Search** saves the extracted texts to `saved_inputs/` in the project root, "
        "scores the match transparently, and generates tailored screening questions + a 5-line recruiter summary."
    )

    col_resume, col_jd = st.columns([1, 1.2])

    with col_resume:
        st.subheader("1. Upload Resume")
        uploader_key = f"resume_uploader_{st.session_state.get('uploader_key', 0)}"
        uploaded_file = st.file_uploader(
            "Accepted formats: PDF, TXT, MD",
            type=["pdf", "txt", "md"],
            key=uploader_key,
        )
        if uploaded_file is not None:
            # Clear any previously loaded sidebar sample when user uploads a file
            st.session_state.pop("sample_resume_bytes", None)
            st.session_state.pop("sample_resume_name", None)
            st.session_state["active_resume_bytes"] = uploaded_file.getvalue()
            st.session_state["active_resume_name"] = uploaded_file.name
            st.info(
                f"Ready: **{uploaded_file.name}** ({len(uploaded_file.getvalue()):,} bytes)",
                icon="📄",
            )
        elif "sample_resume_bytes" in st.session_state:
            st.session_state["active_resume_bytes"] = st.session_state["sample_resume_bytes"]
            st.session_state["active_resume_name"] = st.session_state["sample_resume_name"]
            st.info(
                f"Sample loaded: **{st.session_state['sample_resume_name']}** "
                f"({len(st.session_state['sample_resume_bytes']):,} bytes)",
                icon="🧪",
            )
        else:
            st.session_state.pop("active_resume_bytes", None)
            st.session_state.pop("active_resume_name", None)

    with col_jd:
        st.subheader("2. Paste Job Description")
        jd_text = st.text_area(
            "Job Description",
            height=220,
            placeholder=(
                "Paste the full Job Description here (title, responsibilities, required skills, nice-to-haves)..."
            ),
            key="jd_text_area",
            label_visibility="collapsed",
        )

    search_clicked = st.button("🔍 Search", type="primary", use_container_width=True)

    if search_clicked:
        resume_bytes = st.session_state.get("active_resume_bytes")
        resume_name = st.session_state.get("active_resume_name", "")

        if resume_bytes is None:
            st.error("Please upload a Resume file (or load a sample from the sidebar) before clicking Search.")
            return

        with st.spinner("Extracting text, saving inputs to `saved_inputs/`, and scoring match..."):
            report, resume_doc, error_msg = analyze_resume_against_jd(
                resume_bytes=resume_bytes,
                resume_filename=resume_name,
                jd_text=jd_text,
                gemini_api_key=gemini_key,
                groq_api_key=groq_key,
            )

        if error_msg or report is None:
            st.session_state.pop("latest_report", None)
            _render_error_state(resume_doc, error_msg or "Unknown error during analysis.")
            return

        st.session_state["latest_report"] = report

    if "latest_report" in st.session_state:
        _render_report(st.session_state["latest_report"])


if __name__ == "__main__":
    main()
