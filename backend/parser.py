"""Robust resume (PDF/text) and job description ingestion with edge-case handling."""

from __future__ import annotations

import io
import re
from pathlib import Path

from backend.schemas import ParsedDocument


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
MIN_RESUME_WORDS = 8
LOW_TEXT_WARNING_WORDS = 35


def _clean_extracted_text(text: str) -> str:
    """Normalize whitespace and line breaks while preserving bullet/line structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse runs of 3+ blank lines down to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned


def _count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_+#.-]+", text))


def _looks_like_binary_garbage(raw_bytes: bytes) -> bool:
    """Detect binary blobs disguised as plain text."""
    if not raw_bytes:
        return False
    sample = raw_bytes[:4096]
    if b"\x00" in sample:
        # Could be UTF-16 if BOM is present
        if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
            return False
        return True
    non_text = sum(1 for b in sample if b < 9 or (13 < b < 32))
    return (non_text / len(sample)) > 0.2


def _decode_text_bytes(raw_bytes: bytes) -> str | None:
    if _looks_like_binary_garbage(raw_bytes):
        return None
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None


def _extract_with_pypdf(raw_bytes: bytes) -> tuple[str, int, bool]:
    """Extract text via pypdf. Returns (text, page_count, is_encrypted)."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    if reader.is_encrypted:
        try:
            dec = reader.decrypt("")
            if dec == 0:
                return "", len(reader.pages), True
        except Exception:
            return "", len(reader.pages), True

    pages_text: list[str] = []
    for page in reader.pages:
        pages_text.append(page.extract_text() or "")
    return "\n\n".join(pages_text), len(reader.pages), False


def _extract_with_pdfplumber(raw_bytes: bytes) -> tuple[str, int]:
    """Fallback PDF extractor using pdfplumber for complex layouts or tables."""
    import pdfplumber

    pages_text: list[str] = []
    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            pages_text.append(page.extract_text(x_tolerance=2, y_tolerance=2) or "")
    return "\n\n".join(pages_text), page_count


def _parse_pdf_bytes(raw_bytes: bytes, filename: str) -> ParsedDocument:
    warnings: list[str] = []
    if not raw_bytes.lstrip().startswith(b"%PDF"):
        # Still try parsing only if it isn't clearly random garbage; pypdf will reject invalid headers
        pass

    pypdf_text = ""
    pypdf_pages = 0
    pypdf_err: Exception | None = None

    try:
        pypdf_text, pypdf_pages, is_encrypted = _extract_with_pypdf(raw_bytes)
        if is_encrypted:
            return ParsedDocument(
                ok=False,
                status="malformed",
                filename=filename,
                file_type="pdf",
                parser_used="pypdf",
                page_count=pypdf_pages,
                error_message=(
                    f"'{filename}' is password-protected/encrypted and cannot be read. "
                    "Please upload an unlocked PDF or .txt/.md file."
                ),
            )
    except Exception as exc:
        pypdf_err = exc

    cleaned_pypdf = _clean_extracted_text(pypdf_text)
    parser_used = "pypdf"
    final_text = cleaned_pypdf
    page_count = pypdf_pages

    # Use pdfplumber fallback if pypdf failed or extracted suspiciously little text
    if pypdf_err is not None or _count_words(cleaned_pypdf) < MIN_RESUME_WORDS:
        try:
            plumber_text, plumber_pages = _extract_with_pdfplumber(raw_bytes)
            cleaned_plumber = _clean_extracted_text(plumber_text)
            if _count_words(cleaned_plumber) > _count_words(cleaned_pypdf):
                final_text = cleaned_plumber
                page_count = plumber_pages or page_count
                parser_used = "pdfplumber"
            elif pypdf_err is not None:
                final_text = cleaned_plumber
                page_count = plumber_pages
                parser_used = "pdfplumber"
        except Exception as plumber_exc:
            if pypdf_err is not None:
                return ParsedDocument(
                    ok=False,
                    status="malformed",
                    filename=filename,
                    file_type="pdf",
                    parser_used="pypdf+pdfplumber",
                    error_message=(
                        f"'{filename}' appears to be corrupted or malformed and could not be parsed "
                        f"({type(plumber_exc).__name__}). Please verify the file or upload a valid PDF/TXT."
                    ),
                )

    if page_count == 0 and not final_text:
        return ParsedDocument(
            ok=False,
            status="malformed",
            filename=filename,
            file_type="pdf",
            parser_used=parser_used,
            error_message=f"'{filename}' contains zero readable pages.",
        )

    word_count = _count_words(final_text)
    if word_count == 0:
        return ParsedDocument(
            ok=False,
            status="scanned_pdf",
            filename=filename,
            file_type="pdf",
            parser_used=parser_used,
            page_count=page_count,
            error_message=(
                f"'{filename}' has {page_count} page(s) but 0 extractable words. "
                "It is likely a scanned/image-only PDF. Upload a text-selectable PDF or .txt resume."
            ),
        )

    if word_count < MIN_RESUME_WORDS:
        return ParsedDocument(
            ok=False,
            status="too_short",
            text=final_text,
            filename=filename,
            file_type="pdf",
            parser_used=parser_used,
            page_count=page_count,
            word_count=word_count,
            char_count=len(final_text),
            error_message=(
                f"'{filename}' only yielded {word_count} word(s), which is too sparse for reliable matching "
                "(possible partially scanned PDF)."
            ),
        )

    if word_count < LOW_TEXT_WARNING_WORDS:
        warnings.append(
            f"Resume text is unusually short ({word_count} words). Match confidence may be lower."
        )

    return ParsedDocument(
        ok=True,
        status="ok",
        text=final_text,
        filename=filename,
        file_type="pdf",
        parser_used=parser_used,
        page_count=page_count,
        word_count=word_count,
        char_count=len(final_text),
        warnings=warnings,
    )


def parse_resume_bytes(raw_bytes: bytes, filename: str) -> ParsedDocument:
    """Parse an uploaded resume (.pdf, .txt, .md) with graceful failure modes."""
    safe_name = filename or "uploaded_resume"
    ext = Path(safe_name).suffix.lower()

    if ext and ext not in SUPPORTED_EXTENSIONS:
        return ParsedDocument(
            ok=False,
            status="unsupported",
            filename=safe_name,
            file_type=ext.lstrip(".") or "unknown",
            error_message=(
                f"Unsupported file type '{ext}'. Please upload a .pdf, .txt, or .md resume."
            ),
        )

    if not raw_bytes or len(raw_bytes.strip()) == 0:
        return ParsedDocument(
            ok=False,
            status="empty",
            filename=safe_name,
            file_type=ext.lstrip(".") or "unknown",
            error_message=f"'{safe_name}' is empty (0 usable bytes). Please upload a non-empty resume.",
        )

    if ext == ".pdf" or (not ext and raw_bytes.lstrip().startswith(b"%PDF")):
        return _parse_pdf_bytes(raw_bytes, safe_name)

    decoded = _decode_text_bytes(raw_bytes)
    if decoded is None:
        return ParsedDocument(
            ok=False,
            status="malformed",
            filename=safe_name,
            file_type=ext.lstrip(".") or "txt",
            parser_used="text-decoder",
            error_message=(
                f"'{safe_name}' contains binary or undecodable bytes and cannot be read as text."
            ),
        )

    cleaned = _clean_extracted_text(decoded)
    word_count = _count_words(cleaned)
    if word_count == 0:
        return ParsedDocument(
            ok=False,
            status="empty",
            filename=safe_name,
            file_type=ext.lstrip(".") or "txt",
            parser_used="text-decoder",
            error_message=f"'{safe_name}' contains only whitespace and no readable words.",
        )

    if word_count < MIN_RESUME_WORDS:
        return ParsedDocument(
            ok=False,
            status="too_short",
            text=cleaned,
            filename=safe_name,
            file_type=ext.lstrip(".") or "txt",
            parser_used="text-decoder",
            page_count=1,
            word_count=word_count,
            char_count=len(cleaned),
            error_message=(
                f"'{safe_name}' only contains {word_count} word(s). Please provide a fuller resume."
            ),
        )

    warnings: list[str] = []
    if word_count < LOW_TEXT_WARNING_WORDS:
        warnings.append(
            f"Resume text is unusually short ({word_count} words). Match confidence may be lower."
        )

    return ParsedDocument(
        ok=True,
        status="ok",
        text=cleaned,
        filename=safe_name,
        file_type=ext.lstrip(".") or "txt",
        parser_used="text-decoder",
        page_count=1,
        word_count=word_count,
        char_count=len(cleaned),
        warnings=warnings,
    )


def clean_and_validate_jd(jd_text: str) -> tuple[bool, str, str | None]:
    """Validate and normalize pasted Job Description text."""
    cleaned = _clean_extracted_text(jd_text or "")
    words = _count_words(cleaned)
    if words == 0:
        return False, "", "Please paste a Job Description before searching."
    if words < 10:
        return (
            False,
            cleaned,
            f"Job Description is too short ({words} words). Paste at least a few sentences or requirements.",
        )
    return True, cleaned, None
