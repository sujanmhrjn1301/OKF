"""
document_uploader.py -- Universal Legal Document Classifier, Chunker, and Supabase Ingestion

Architecture & Pipeline:
  1. PDF Validation & Security:
     - Validates PDF magic bytes, PyMuPDF structure, encryption/password lock,
       page count limits (1..300), and non-empty extractable text.
  2. Document Decision Engine:
     - Deterministically classifies repository statutes and inspects uploaded PDFs:
       * 'constitution' : The Constitution of Nepal (Parts, Articles, Clauses, Schedules)
       * 'code'         : Statutory Codes (National Penal Code, Criminal Procedure Code)
       * 'act'          : Acts of Nepal (Chapters, Sections, Subsections, Clauses, Provisos, Schedules)
       * 'general'      : Rules, Directives, Regulations, or general legal PDFs
  3. Domain-Aware Chunker:
     - Parses structural units (Articles, Sections, Schedules, or semantic page blocks).
  4. Batch Vectorizer (with FTS fallback):
     - Computes 1536-dim embeddings via OpenRouter when available; gracefully falls back to
       NULL embeddings so PostgreSQL FTS indexing and retrieval proceed uninterrupted.
  5. User Vault Storage:
     - Stores PDFs locally or in a private Supabase Storage bucket with unique UUIDs
       and per-user isolated chunks/citation edges.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(encoding="utf-8")

try:
    import fitz  # PyMuPDF
except ImportError:
    sys.exit("ERROR: PyMuPDF is required. Install with: pip install PyMuPDF")

import psycopg2
import psycopg2.extras
import requests
from dotenv import load_dotenv

from db_schema import get_db_connection

# Load environment
load_dotenv(Path(__file__).with_name(".env"))

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/embeddings"
MODEL_NAME = os.getenv("OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free")
EMBEDDING_DIM = 1536
BATCH_SIZE = 40
MAX_PDF_PAGES = 300
logger = logging.getLogger(__name__)


# ============================================================================
# Deterministic Metadata Registry for Repository Legal PDFs
# ============================================================================

KNOWN_REPO_PDFS: dict[str, dict[str, Any]] = {
    "const": {
        "doc_id": "constitution",
        "title": "Constitution of Nepal, 2015",
        "short_title": "Constitution of Nepal",
        "doc_category": "constitution",
        "year_bs": 2072,
        "year_ad": 2015,
        "act_number": "Constitution 2072",
        "tags": ["constitutional_law", "fundamental_rights", "state_structure", "nepal"],
    },
    "national_criminal_procedure": {
        "doc_id": "criminal_procedure",
        "title": "The National Criminal Procedure (Code) Act, 2017",
        "short_title": "National Criminal Procedure Code",
        "doc_category": "code",
        "year_bs": 2074,
        "year_ad": 2017,
        "act_number": "Act No. 37 of 2074 (2017)",
        "tags": ["criminal_procedure", "investigation", "bail", "trial", "nepal_law"],
    },
    "national_penal_code": {
        "doc_id": "national_penal_code",
        "title": "The National Penal (Code) Act, 2017",
        "short_title": "National Penal Code",
        "doc_category": "code",
        "year_bs": 2074,
        "year_ad": 2017,
        "act_number": "Act No. 36 of 2074 (2017)",
        "tags": ["penal_code", "criminal_offences", "punishment", "nepal_law"],
    },
    "electronic_transaction_act": {
        "doc_id": "electronic_transaction_act",
        "title": "The Electronic Transactions Act, 2063 (2008)",
        "short_title": "Electronic Transactions Act",
        "doc_category": "act",
        "year_bs": 2063,
        "year_ad": 2006,
        "act_number": "Act No. 27 of 2063",
        "tags": ["cyber_law", "electronic_transactions", "digital_signature", "nepal_law"],
    },
    "e-commerce_act": {
        "doc_id": "e_commerce_act",
        "title": "Electronic Commerce Act, 2081 (2025)",
        "short_title": "Electronic Commerce Act",
        "doc_category": "act",
        "year_bs": 2081,
        "year_ad": 2025,
        "act_number": "Act No. 13 of 2081 (2025)",
        "tags": ["e_commerce", "consumer_protection", "digital_commerce", "nepal_law"],
    },
    "e_commerce_act": {
        "doc_id": "e_commerce_act",
        "title": "Electronic Commerce Act, 2081 (2025)",
        "short_title": "Electronic Commerce Act",
        "doc_category": "act",
        "year_bs": 2081,
        "year_ad": 2025,
        "act_number": "Act No. 13 of 2081 (2025)",
        "tags": ["e_commerce", "consumer_protection", "digital_commerce", "nepal_law"],
    },
    "privacy_act": {
        "doc_id": "privacy_act",
        "title": "The Privacy Act, 2075 (2018)",
        "short_title": "Privacy Act",
        "doc_category": "act",
        "year_bs": 2075,
        "year_ad": 2018,
        "act_number": "Act No. 14 of 2075 (2018)",
        "tags": ["privacy", "personal_data", "fundamental_rights", "nepal_law"],
    },
    "right_to_information": {
        "doc_id": "right_to_information",
        "title": "Right to Information Act, 2064 (2007)",
        "short_title": "Right to Information Act",
        "doc_category": "act",
        "year_bs": 2064,
        "year_ad": 2007,
        "act_number": "Act No. 4 of 2064",
        "tags": ["right_to_information", "transparency", "public_body", "nepal_law"],
    },
    "narcotic_drugs_control_act_2033": {
        "doc_id": "narcotic_drugs_control_act_2033",
        "title": "Narcotic Drugs (Control) Act, 2033 (1976)",
        "short_title": "Narcotic Drugs (Control) Act",
        "doc_category": "act",
        "year_bs": 2033,
        "year_ad": 1976,
        "act_number": "Act No. 24 of 2033 (1976)",
        "tags": ["narcotic_drugs", "controlled_substances", "criminal_law", "nepal_law"],
    },
    "banking_offence_and_punishment_act": {
        "doc_id": "banking_offence_and_punishment_act",
        "title": "Banking Offence and Punishment Act, 2064 (2008)",
        "short_title": "Banking Offence and Punishment Act",
        "doc_category": "act",
        "year_bs": 2064,
        "year_ad": 2008,
        "act_number": "Act of 2064 (2008)",
        "tags": ["banking_offence", "financial_crime", "cheque_dishonour", "nepal_law"],
    },
}


# ============================================================================
# Data Models
# ============================================================================

@dataclass
class DocumentProfile:
    doc_id: str
    title: str
    short_title: str
    doc_category: str  # 'constitution' | 'code' | 'act' | 'general'
    year_bs: int | None = None
    year_ad: int | None = None
    act_number: str | None = None
    jurisdiction: str = "Nepal"
    language: str = "en"
    total_pages: int = 0
    confidence_score: float = 1.0
    detected_markers: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class ParsedChunk:
    chunk_index: int
    doc_type: str            # 'article' | 'section' | 'schedule' | 'preamble' | 'general'
    structural_ref: str      # e.g., 'Section 9A', 'Article 20', 'Schedule 1'
    unit_number: int | None
    parent_number: int | None
    parent_title: str
    title: str
    content: str
    page: int
    clause_count: int = 0
    sub_clause_count: int = 0
    proviso_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    unit_label: str | None = None
    scope_label: str = ""
    part_index: int = 1
    part_total: int = 1


# ============================================================================
# PDF Security & Structural Validation
# ============================================================================

def _open_pdf_stream(pdf_path: str | Path) -> fitz.Document:
    """Open a PDF from an in-memory bytes buffer so no Win32 file handle is held by MuPDF."""
    data = Path(pdf_path).read_bytes()
    return fitz.open(stream=data, filetype="pdf")


def validate_pdf_file(pdf_path: str | Path, max_pages: int = MAX_PDF_PAGES) -> int:
    """
    Validate that the file is a readable, unencrypted, non-empty PDF within page limits.
    Returns total page count on success; raises ValueError on invalid/corrupt/encrypted/empty PDFs.
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    data = path.read_bytes()
    if len(data) == 0:
        raise ValueError("Uploaded PDF file is empty.")

    if not data[:8].startswith(b"%PDF-"):
        raise ValueError("Invalid file format: missing %PDF- header.")

    doc = None
    try:
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise ValueError("Invalid or corrupted PDF file.") from exc

        if doc.needs_pass:
            if not doc.authenticate(""):
                raise ValueError("Encrypted or password-protected PDF files are not supported.")

        total_pages = len(doc)
        if total_pages < 1:
            raise ValueError("PDF contains zero pages.")
        if total_pages > max_pages:
            raise ValueError(f"PDF exceeds maximum allowed page limit ({total_pages} > {max_pages}).")

        has_text = False
        for i in range(total_pages):
            if doc[i].get_text().strip():
                has_text = True
                break
        if not has_text:
            raise ValueError("PDF contains no extractable text.")

        return total_pages
    finally:
        if doc is not None:
            doc.close()


# ============================================================================
# Decision Engine: Document Classifier
# ============================================================================

_ACT_DISQUALIFIERS_RE = re.compile(
    r"(?:An\s+Act\s+(?:Made|Formulated|Promulgated|Enacted|to\s+Make)"
    r"|Act\s+(?:Number|No\.?)\s*\d+"
    r"|National\s+Penal\s*\(Code\)\s*Act"
    r"|National\s+Criminal\s+Procedure\s*\(Code\)\s*Act)",
    re.IGNORECASE,
)


def detect_document_type(pdf_path: Path) -> DocumentProfile:
    """Analyze the uploaded PDF to decide if it is the Constitution, a Code/Act, or a general document."""
    total_pages = validate_pdf_file(pdf_path)

    stem_key = pdf_path.stem.lower().strip()
    if stem_key in KNOWN_REPO_PDFS:
        spec = KNOWN_REPO_PDFS[stem_key]
        return DocumentProfile(
            doc_id=spec["doc_id"],
            title=spec["title"],
            short_title=spec["short_title"],
            doc_category=spec["doc_category"],
            year_bs=spec.get("year_bs"),
            year_ad=spec.get("year_ad"),
            act_number=spec.get("act_number"),
            total_pages=total_pages,
            confidence_score=1.0,
            detected_markers=[f"Deterministic repository match ({pdf_path.name})"],
            tags=list(spec.get("tags", [])),
        )

    doc = _open_pdf_stream(pdf_path)
    try:
        sample_text = ""
        for i in range(min(3, total_pages)):
            sample_text += f"\n--- Page {i + 1} ---\n" + doc[i].get_text()
        first_page_text = doc[0].get_text() if total_pages > 0 else ""
    finally:
        if doc is not None:
            doc.close()

    detected_markers: list[str] = []

    # 1. Constitution Check:
    #    - Must declare "The Constitution of Nepal" prominently in the title/first page
    #    - MUST NOT be an ordinary statute referencing "Article 296 of the Constitution"
    has_act_disqualifier = bool(_ACT_DISQUALIFIERS_RE.search(sample_text))
    has_const_heading = bool(
        re.search(r"(?:^|\n)\s*The\s+Constitution\s+of\s+Nepal\b", first_page_text, re.IGNORECASE)
    )
    has_const_structure = bool(
        re.search(r"Part\s*[-–]?\s*1\s+Preliminary", sample_text, re.IGNORECASE)
        and re.search(r"Article\s+\d+", sample_text, re.IGNORECASE)
    )

    if has_const_heading and has_const_structure and not has_act_disqualifier:
        detected_markers.append("Constitutional Title & Part/Article markers")
        return DocumentProfile(
            doc_id="constitution",
            title="Constitution of Nepal, 2015",
            short_title="Constitution of Nepal",
            doc_category="constitution",
            year_bs=2072,
            year_ad=2015,
            act_number="Constitution 2072",
            total_pages=total_pages,
            confidence_score=0.98,
            detected_markers=detected_markers,
            tags=["constitutional_law", "fundamental_rights", "nepal"],
        )

    # 2. Statutory Act / Code Check
    is_act = bool(
        re.search(r"\bAct\b", sample_text, re.IGNORECASE)
        and (
            re.search(r"Act\s+(?:Number|No\.?)\s*\d+", sample_text, re.IGNORECASE)
            or re.search(r"An\s+Act\s+(?:Made|Formulated|Promulgated|Enacted|to\s+Make)\b", sample_text, re.IGNORECASE)
            or re.search(r"Preamble\s*[:,]", sample_text, re.IGNORECASE)
            or re.search(r"Date\s+of\s+(?:Authentication|Assent)", sample_text, re.IGNORECASE)
            or re.search(r"Chapter\s*[-–]?\s*\d+", sample_text, re.IGNORECASE)
            or re.search(r"Short\s+title\s+and\s+commencement", sample_text, re.IGNORECASE)
        )
    )

    if is_act:
        detected_markers.append("Statutory enactment markers (Preamble, Act Number, Chapters, Sections)")

        title_match = re.search(
            r"(?:^|\n)\s*((?:The\s+)?(?:National\s+)?[A-Z][A-Za-z\s,\-–\(\)]+Act,\s*\d{4}(?:\s*\(\d{4}\))?)",
            sample_text,
        )
        if not title_match:
            title_match = re.search(r"(?:^|\n)\s*([A-Z][A-Za-z\s,\-–\(\)]+Act[^\n]*)", sample_text)

        title = title_match.group(1).strip() if title_match else pdf_path.stem.replace("_", " ").title()
        clean_slug = re.sub(r"[^a-z0-9]+", "_", pdf_path.stem.lower()).strip("_")

        act_no_match = re.search(r"Act\s+(?:Number|No\.?)\s*(\d+[^\n]*)", sample_text, re.IGNORECASE)
        act_number = f"Act No. {act_no_match.group(1).strip()}" if act_no_match else None

        year_bs = None
        year_ad = None
        years_found = [int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", sample_text)]
        for y in years_found:
            if y >= 2030 and not year_bs:
                year_bs = y
            elif y < 2030 and not year_ad:
                year_ad = y

        doc_category = "code" if "(Code)" in title or "Penal Code" in title else "act"

        return DocumentProfile(
            doc_id=clean_slug,
            title=title,
            short_title=title.replace("The ", "").split(",")[0].strip(),
            doc_category=doc_category,
            year_bs=year_bs,
            year_ad=year_ad,
            act_number=act_number,
            total_pages=total_pages,
            confidence_score=0.95,
            detected_markers=detected_markers,
            tags=[clean_slug, doc_category, "nepal_law"],
        )

    # 3. Fallback: General Legal / Policy Document
    detected_markers.append("General legal document without standard Act/Constitutional layout")
    clean_slug = re.sub(r"[^a-z0-9]+", "_", pdf_path.stem.lower()).strip("_") or "uploaded_document"
    title = pdf_path.stem.replace("_", " ").replace("-", " ").title()

    return DocumentProfile(
        doc_id=clean_slug,
        title=title,
        short_title=title,
        doc_category="general",
        total_pages=total_pages,
        confidence_score=0.80,
        detected_markers=detected_markers,
        tags=[clean_slug, "general_legal"],
    )


# ============================================================================
# Chunker 1: Generic Act / Statutory Code Parser
# ============================================================================

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ue000-\uf8ff]")
_LEADING_FOOTNOTE_GLYPH_RE = re.compile(r"^[\u203d\u221d\u2660\u2663\u2665\u2666\u2020\u2021\u2217\u25cf\u2295\u2297\u00aa\u00ba*•]+\s*")


def clean_statutory_text(text: str, page_num: int | None = None) -> str:
    """Normalize extracted PDF text, removing watermarks, control markers, and edge page numbers without stripping section numbers."""
    text = re.sub(r"www\.lawcommission\.gov\.np", "", text, flags=re.IGNORECASE)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = re.sub(r"\r\n|\r", "\n", text)
    lines = text.split("\n")
    cleaned_lines: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        # Strip standalone page number only if it's near page header/footer and matches page_num
        if page_num is not None and stripped.isdigit() and int(stripped) == page_num:
            if idx <= 2 or idx >= len(lines) - 3:
                continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


_SECTION_TITLE_CHARS = r"[A-Z][A-Za-z0-9\s,\-–\(\)\/'’&.]+"
_AMENDMENT_LINE_RE = re.compile(
    r"(?:Amendment\)\s*Act|Nepal\s+Acts\s+Amendment\s+Act|\((?:First|Second|Third|Fourth|Fifth|Sixth)\s+Amendment\))",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^(Part|Chapter)\s*[-–—]?\s*(\d{1,3})\s*(.*)$", re.IGNORECASE)
_SCHED_RE = re.compile(
    r"^(Schedule\s*[-–—]?\s*(\d{1,3}|[A-Z]))(?:\s*(.*))?$",
    re.IGNORECASE,
)
_SCHED_VALID_REM_RE = re.compile(
    r"^(?:$|[:\-–—]\s*[A-Z][A-Za-z0-9\s,\-–\(\)\/'’&]{0,80}$|\(Relat(?:ing|ed)\s+to[^)]{0,100}\)\s*$)",
    re.IGNORECASE,
)
_PROSE_HEADING_REJECT_RE = re.compile(
    r"(?:^[,;]|"
    r"\b(?:Sections?|Articles?|Rules?|Sub-?sections?|Clauses?)\s+\d+|"
    r"\b(?:of\s+this\s+Act|shall\s+be|may\s+be|as\s+prescribed|pursuant\s+to|referred\s+to\s+in)\b)",
    re.IGNORECASE,
)
_ROMAN_OR_ALPHA_RE = re.compile(r"^[A-Z]{0,2}$")


def _is_valid_heading_remainder(remainder: str) -> bool:
    """Accept only empty or short title-like remainders on Part/Chapter/Schedule headings; reject body prose."""
    rem = remainder.strip()
    if not rem:
        return True
    if rem.startswith((",", ";", ")")):
        return False
    clean_rem = rem.lstrip(":-–—. ").strip()
    if not clean_rem:
        return True
    if len(clean_rem) > 90:
        return False
    if _PROSE_HEADING_REJECT_RE.search(rem):
        return False
    # Reject multi-sentence prose (period followed by space and more text)
    if re.search(r"\.\s+[A-Za-z]", clean_rem):
        return False
    return True


def _normalize_section_line(line_str: str) -> str:
    """Strip control/PUA chars and leading Law Commission footnote symbols before checking headers."""
    cleaned = _CONTROL_CHARS_RE.sub("", line_str).strip()
    return _LEADING_FOOTNOTE_GLYPH_RE.sub("", cleaned).strip()


def _parse_section_label(raw_num: str, raw_suffix: str) -> tuple[int, str, str]:
    base_num = int(raw_num)
    suffix = (raw_suffix or "").upper()
    return base_num, suffix, f"{base_num}{suffix}"


def parse_statutory_pages(
    page_texts: list[tuple[int, str]],
    profile: DocumentProfile,
) -> list[ParsedChunk]:
    """Parse cleaned (page_num, text) tuples for a Constitution, Act, Code, or Rule into structural chunks."""
    chunks: list[ParsedChunk] = []
    chunk_index = 0

    is_constitution = profile.doc_category == "constitution"
    unit_prefix = "Article" if is_constitution else "Section"
    unit_doc_type = "article" if is_constitution else "section"
    parent_prefix = "Part" if is_constitution else "Chapter"

    current_parent_num = 1
    current_parent_title = "Preliminary"
    awaiting_parent_title = False

    # Region state machine: 'preamble' -> 'body' -> 'schedule'
    region = "preamble"
    seen_preamble_or_enactment = False
    chapter_scoped_numbering = False
    last_section_parent_num = 0
    seen_labels_in_scope: set[tuple[str, str]] = set()
    seen_schedules: set[str] = set()

    current_unit_text: list[str] = []
    current_unit_ref = "Preamble"
    current_unit_num: int | None = None
    current_unit_label: str | None = "Preamble"
    current_scope_label = ""
    current_unit_parent_num = 1
    current_unit_parent_title = "Preliminary"
    current_unit_title = "Preamble and Preliminary"
    current_unit_page = 1
    current_unit_type = "preamble"

    pending_sec_base: int | None = None
    pending_sec_suffix: str = ""
    pending_sec_had_dot: bool = False
    pending_page: int = 1
    last_base_num = 0
    last_suffix = ""

    def _scope_for_current() -> str:
        if current_unit_type in ("preamble", "schedule"):
            return ""
        return f"{parent_prefix} {current_parent_num}" if chapter_scoped_numbering else ""

    def flush_unit() -> None:
        nonlocal chunk_index
        if current_unit_text:
            body = "\n".join(current_unit_text).strip()
            if body:
                cl_count = len(re.findall(r"^\s*\([a-z]\)", body, re.MULTILINE))
                sub_count = len(re.findall(r"^\s*\(\d+\)", body, re.MULTILINE))
                prov_count = len(re.findall(r"Provided that", body, re.IGNORECASE))
                scope = current_scope_label
                ref_display = f"{scope} — {current_unit_ref}" if scope else current_unit_ref

                chunks.append(ParsedChunk(
                    chunk_index=chunk_index,
                    doc_type=current_unit_type,
                    structural_ref=current_unit_ref,
                    unit_number=current_unit_num,
                    unit_label=current_unit_label,
                    scope_label=scope,
                    part_index=1,
                    part_total=1,
                    parent_number=current_unit_parent_num,
                    parent_title=current_unit_parent_title,
                    title=current_unit_title,
                    content=f"## {ref_display}: {current_unit_title}\n\n{body}",
                    page=current_unit_page,
                    clause_count=cl_count,
                    sub_clause_count=sub_count,
                    proviso_count=prov_count,
                    metadata={
                        "doc_id": profile.doc_id,
                        "page": current_unit_page,
                        "chapter": current_unit_parent_num,
                        "unit_label": current_unit_label,
                        "scope_label": scope,
                        "part_index": 1,
                        "part_total": 1,
                    },
                ))
                chunk_index += 1

    def _can_accept_section(base_num: int, suffix: str, is_short_title: bool) -> bool:
        nonlocal chapter_scoped_numbering
        if region == "schedule":
            return False
        if not seen_preamble_or_enactment and not is_short_title:
            return False
        if region == "preamble" and not is_short_title and base_num != 1:
            return False
        if last_base_num == 0:
            return base_num == 1 or (region == "body" and base_num <= 5)
        # Sequential next integer or small gap (e.g. repealed section)
        if base_num > last_base_num and base_num <= last_base_num + 25:
            return True
        # Lettered amendment right after base section (e.g. 9 -> 9A -> 9B -> ... -> 9I)
        if base_num == last_base_num and suffix and suffix > last_suffix:
            return True
        # Chapter/Part-restarted numbering (Rules/Regulations that restart at 1 in a new chapter)
        if base_num == 1 and current_parent_num > last_section_parent_num:
            chapter_scoped_numbering = True
            return True
        return False

    def _start_section(base_num: int, suffix: str, s_title: str, page_num: int, first_line: str) -> None:
        nonlocal region, last_base_num, last_suffix, last_section_parent_num
        nonlocal current_unit_ref, current_unit_num, current_unit_label, current_scope_label
        nonlocal current_unit_parent_num, current_unit_parent_title
        nonlocal current_unit_title, current_unit_page, current_unit_type, current_unit_text
        nonlocal pending_sec_base, pending_sec_suffix, awaiting_parent_title

        flush_unit()
        region = "body"
        awaiting_parent_title = False
        last_base_num = base_num
        last_suffix = suffix
        last_section_parent_num = current_parent_num
        label = f"{base_num}{suffix}"
        current_unit_type = unit_doc_type
        current_unit_ref = f"{unit_prefix} {label}"
        current_unit_num = base_num
        current_unit_label = label
        current_scope_label = _scope_for_current()
        current_unit_parent_num = current_parent_num
        current_unit_parent_title = current_parent_title
        current_unit_title = s_title
        current_unit_page = page_num
        current_unit_text = [first_line]
        seen_labels_in_scope.add((current_scope_label, label))
        pending_sec_base = None
        pending_sec_suffix = ""

    for page_num, text in page_texts:
        lines = text.split("\n")
        for raw_line in lines:
            line_str = raw_line.strip()
            if not line_str:
                continue

            norm_line = _normalize_section_line(line_str)

            if not seen_preamble_or_enactment and re.search(
                r"^(?:Preamble\b|Be\s+it\s+enacted\b|(?:Part|Chapter)\s*[-–—]?\s*1\b|Now,?\s+therefore\b)",
                norm_line,
                re.IGNORECASE,
            ):
                seen_preamble_or_enactment = True
                if re.search(r"^(?:Part|Chapter)\s*[-–—]?\s*1\b", norm_line, re.IGNORECASE):
                    region = "body"

            # Check Schedule Header (only after body sections have started, and must be a true heading, not prose)
            sched_match = _SCHED_RE.match(norm_line)
            if (
                sched_match
                and last_base_num >= 1
                and _SCHED_VALID_REM_RE.match((sched_match.group(3) or "").strip())
            ):
                sched_token = re.sub(r"\s*[-–—]\s*", " ", sched_match.group(1)).strip().title()
                if sched_token not in seen_schedules:
                    seen_schedules.add(sched_token)
                    sched_id = sched_match.group(2).upper()
                    sched_rem = (sched_match.group(3) or "").strip().lstrip(":-–—. ").strip()
                    flush_unit()
                    region = "schedule"
                    awaiting_parent_title = False
                    pending_sec_base = None
                    pending_sec_suffix = ""
                    current_unit_ref = sched_token
                    current_unit_num = int(sched_id) if sched_id.isdigit() else None
                    current_unit_label = sched_token
                    current_scope_label = ""
                    current_unit_parent_num = current_parent_num
                    current_unit_parent_title = current_parent_title
                    current_unit_title = sched_rem if sched_rem else f"{sched_token} of {profile.title}"
                    current_unit_page = page_num
                    current_unit_type = "schedule"
                    current_unit_text = [norm_line]
                    continue

            # Inside a Schedule, never parse Chapters or numbered rows as new Sections
            if region == "schedule":
                current_unit_text.append(line_str)
                continue

            # Check Part / Chapter Header (with strict prose rejection)
            chap_match = _HEADING_RE.match(norm_line)
            if chap_match and _is_valid_heading_remainder(chap_match.group(3) or ""):
                heading_kind = chap_match.group(1).title()
                if (is_constitution and heading_kind == "Part") or (not is_constitution and heading_kind in ("Chapter", "Part")):
                    region = "body"
                    current_parent_num = int(chap_match.group(2))
                    rem_title = (chap_match.group(3) or "").strip().lstrip(":-–—. ").strip()
                    if rem_title:
                        current_parent_title = rem_title
                        awaiting_parent_title = False
                    else:
                        awaiting_parent_title = True
                    pending_sec_base = None
                    pending_sec_suffix = ""
                    continue

            # Capture a standalone title line immediately following "Chapter-2\nOffences..."
            if awaiting_parent_title:
                awaiting_parent_title = False
                if (
                    len(norm_line) <= 90
                    and not re.match(r"^(?:Section|Article|Rule)?\s*\d", norm_line, re.IGNORECASE)
                    and not _PROSE_HEADING_REJECT_RE.search(norm_line)
                    and not re.search(r"\.\s+[A-Za-z]", norm_line)
                ):
                    current_parent_title = norm_line.rstrip(":.")
                    continue

            # Pending isolated section number waiting for its title on the next line
            if pending_sec_base is not None:
                if _AMENDMENT_LINE_RE.search(norm_line):
                    pending_sec_base = None
                    pending_sec_suffix = ""
                    current_unit_text.append(line_str)
                    continue

                # Repealed / blanked section placeholder like "12A.\n.........."
                if norm_line.startswith(("...", "…", "∝", "....")):
                    pending_sec_base = None
                    pending_sec_suffix = ""
                    continue

                m_title = re.match(
                    rf"^({_SECTION_TITLE_CHARS}?)(?::|\.\s*\(1\)|\s*\(1\)|$)",
                    norm_line,
                )
                has_heading_delimiter = ":" in norm_line or "(1)" in norm_line
                cand_title = m_title.group(1).strip().rstrip(":.") if m_title else ""
                is_short_title = bool(re.search(r"(?:Short\s+title|Constitution\s+as\s+fundamental\s+law)", cand_title, re.IGNORECASE))
                if (
                    cand_title
                    and len(cand_title) < 140
                    and (pending_sec_had_dot or has_heading_delimiter)
                    and _can_accept_section(pending_sec_base, pending_sec_suffix, is_short_title)
                ):
                    label_str = f"{pending_sec_base}{pending_sec_suffix}"
                    _start_section(
                        pending_sec_base,
                        pending_sec_suffix,
                        cand_title,
                        pending_page,
                        f"{label_str}. {norm_line}",
                    )
                    continue

                pending_sec_base = None
                pending_sec_suffix = ""

            # Case B: Isolated section/article number e.g. "1.", "9A.", "Section 6.", "Article 18.", or bare "34"
            m_isolated = re.match(
                r"^(?:(?:Section|Article|Rule)\s+)?(\d{1,4})([A-Z]{0,2})(\.?)\s*$",
                norm_line,
                re.IGNORECASE,
            )
            if m_isolated:
                raw_suffix = m_isolated.group(2)
                # Require uppercase letter suffix (avoid matching lowercase words)
                if raw_suffix == raw_suffix.upper() and _ROMAN_OR_ALPHA_RE.match(raw_suffix):
                    cand_base, cand_suf, _ = _parse_section_label(m_isolated.group(1), raw_suffix)
                    had_dot = bool(m_isolated.group(3)) or norm_line.lower().startswith(("section", "article", "rule"))
                    if cand_base >= 1 and (
                        had_dot
                        or (region == "body" and last_base_num < cand_base <= last_base_num + 5)
                    ):
                        pending_sec_base = cand_base
                        pending_sec_suffix = cand_suf
                        pending_sec_had_dot = had_dot
                        pending_page = page_num
                        continue

            # Case A: Section/Article Number and Title on the same line
            m_same = re.match(
                rf"^(?:(?:Section|Article|Rule)\s+)?(\d{{1,4}})([A-Z]{{0,2}})\.\s+({_SECTION_TITLE_CHARS}?)(?::|\.\s*\(1\)|\s*\(1\)|$)",
                norm_line,
            )
            if m_same:
                cand_base, cand_suf, _ = _parse_section_label(m_same.group(1), m_same.group(2))
                s_title = m_same.group(3).strip().rstrip(":.")
                is_amendment = bool(_AMENDMENT_LINE_RE.search(norm_line))
                is_short_title = bool(re.search(r"(?:Short\s+title|Constitution\s+as\s+fundamental\s+law)", s_title, re.IGNORECASE))
                has_delimiter = ":" in norm_line or "(1)" in norm_line
                if (
                    not is_amendment
                    and s_title
                    and len(s_title) < 140
                    and (region == "body" or has_delimiter or is_short_title)
                    and _can_accept_section(cand_base, cand_suf, is_short_title)
                ):
                    _start_section(cand_base, cand_suf, s_title, page_num, norm_line)
                    continue

            current_unit_text.append(line_str)

    flush_unit()
    return split_oversized_provisions(chunks)


_SUBCLAUSE_SPLIT_RE = re.compile(
    r"(?=\n\s*(?:\(\d+\)|\([a-z]{1,2}\)|Provided\s+that\b|Explanation\s*:))",
    re.IGNORECASE,
)


def _split_text_at_boundaries(body: str, max_body_chars: int, hard_body_cap: int) -> list[str]:
    """Split a single provision body at sub-clause/paragraph/sentence boundaries without rewriting text."""
    if len(body) <= max_body_chars:
        return [body]

    # Step 1: split on sub-clause / proviso / explanation boundaries
    segments = [seg for seg in _SUBCLAUSE_SPLIT_RE.split(body) if seg.strip()]
    if len(segments) <= 1:
        # Step 2: fall back to blank-line paragraphs or individual lines
        segments = [seg for seg in re.split(r"\n{2,}", body) if seg.strip()]
    if len(segments) <= 1:
        segments = [seg for seg in body.split("\n") if seg.strip()]

    # Ensure no single segment itself exceeds hard_body_cap (split at newline/sentence/word boundary)
    bounded_segments: list[str] = []
    for seg in segments:
        if len(seg) <= hard_body_cap:
            bounded_segments.append(seg)
            continue
        # Sub-split oversized segment by lines first, then by sentences/spaces
        sub_lines = seg.split("\n")
        buf = ""
        for ln in sub_lines:
            cand = f"{buf}\n{ln}".strip() if buf else ln.strip()
            if len(cand) <= max_body_chars:
                buf = cand
            else:
                if buf:
                    bounded_segments.append(buf)
                if len(ln) <= hard_body_cap:
                    buf = ln.strip()
                else:
                    # Last-resort word-boundary slice for giant single-line blocks
                    words = ln.split(" ")
                    wbuf = ""
                    for w in words:
                        wcand = f"{wbuf} {w}".strip() if wbuf else w
                        if len(wcand) <= max_body_chars:
                            wbuf = wcand
                        else:
                            if wbuf:
                                bounded_segments.append(wbuf)
                            wbuf = w
                    buf = wbuf
        if buf:
            bounded_segments.append(buf)

    # Greedily pack adjacent segments from the SAME provision up to max_body_chars
    parts: list[str] = []
    current = ""
    for seg in bounded_segments:
        clean_seg = seg.strip()
        if not clean_seg:
            continue
        candidate = f"{current}\n{clean_seg}" if current else clean_seg
        if len(candidate) <= max_body_chars:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = clean_seg
    if current:
        parts.append(current)

    return parts or [body]


def split_oversized_provisions(
    chunks: list[ParsedChunk],
    *,
    max_chars: int = 2500,
    hard_cap: int = 5500,
) -> list[ParsedChunk]:
    """Split provisions over ~max_chars at sub-clause boundaries, repeating the exact provision header."""
    result: list[ParsedChunk] = []
    new_index = 0

    for chunk in chunks:
        if len(chunk.content) <= max_chars:
            chunk.chunk_index = new_index
            result.append(chunk)
            new_index += 1
            continue

        # Separate the leading "## <ref>: <title>\n\n" header from the provision body
        if "\n\n" in chunk.content and chunk.content.startswith("## "):
            header_line, body = chunk.content.split("\n\n", 1)
        else:
            header_line, body = f"## {chunk.structural_ref}: {chunk.title}", chunk.content

        overhead = len(header_line) + 2
        max_body = max(600, max_chars - overhead)
        hard_body = max(1200, hard_cap - overhead)
        parts = _split_text_at_boundaries(body, max_body, hard_body)

        if len(parts) <= 1:
            chunk.chunk_index = new_index
            result.append(chunk)
            new_index += 1
            continue

        total_parts = len(parts)
        for p_idx, part_body in enumerate(parts, start=1):
            meta = dict(chunk.metadata or {})
            meta["part_index"] = p_idx
            meta["part_total"] = total_parts
            result.append(
                ParsedChunk(
                    chunk_index=new_index,
                    doc_type=chunk.doc_type,
                    structural_ref=chunk.structural_ref,
                    unit_number=chunk.unit_number,
                    unit_label=chunk.unit_label,
                    scope_label=chunk.scope_label,
                    part_index=p_idx,
                    part_total=total_parts,
                    parent_number=chunk.parent_number,
                    parent_title=chunk.parent_title,
                    title=chunk.title,
                    content=f"{header_line}\n\n{part_body}",
                    page=chunk.page,
                    clause_count=len(re.findall(r"^\s*\([a-z]\)", part_body, re.MULTILINE)),
                    sub_clause_count=len(re.findall(r"^\s*\(\d+\)", part_body, re.MULTILINE)),
                    proviso_count=len(re.findall(r"Provided that", part_body, re.IGNORECASE)),
                    metadata=meta,
                )
            )
            new_index += 1

    return result


def parse_act_document(pdf_path: Path, profile: DocumentProfile) -> list[ParsedChunk]:
    """Parse any Constitution, Act, Statutory Code, or Rule of Nepal into structural units."""
    doc = None
    try:
        doc = _open_pdf_stream(pdf_path)
        total_pages = len(doc)
        page_texts: list[tuple[int, str]] = []
        for pno in range(total_pages):
            raw = doc[pno].get_text()
            page_texts.append((pno + 1, clean_statutory_text(raw, page_num=pno + 1)))
    finally:
        if doc is not None:
            doc.close()

    return parse_statutory_pages(page_texts, profile)


class ChunkValidationError(ValueError):
    """Raised when parsed chunks fail pre-ingest quality gates."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _is_prose_parent_title(title: str) -> bool:
    t = (title or "").strip()
    if not t:
        return False
    if len(t) > 100:
        return True
    if _PROSE_HEADING_REJECT_RE.search(t):
        return True
    if re.search(r"\.\s+[A-Za-z]", t):
        return True
    return False


def validate_parsed_chunks(
    pdf_path: Path,
    profile: DocumentProfile,
    chunks: list[ParsedChunk],
    *,
    min_coverage_pct: float = 97.0,
    max_chunk_chars: int = 6000,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Run hard quality gates on parsed chunks before DB ingestion."""
    doc = None
    try:
        doc = _open_pdf_stream(pdf_path)
        cleaned_pages = [clean_statutory_text(doc[i].get_text(), page_num=i + 1) for i in range(len(doc))]
    finally:
        if doc is not None:
            doc.close()

    # Count non-whitespace source characters excluding standalone Chapter/Part headings and repealed dots
    source_lines: list[str] = []
    for page_txt in cleaned_pages:
        for ln in page_txt.splitlines():
            s = _normalize_section_line(ln.strip())
            if not s or s.startswith(("...", "…", "....")):
                continue
            hm = _HEADING_RE.match(s)
            if hm and _is_valid_heading_remainder(hm.group(3) or ""):
                continue
            source_lines.append(s)
    source_nonws = len(re.sub(r"\s+", "", "".join(source_lines)))

    parsed_bodies: list[str] = []
    for c in chunks:
        if "\n\n" in c.content and c.content.startswith("## "):
            _, body = c.content.split("\n\n", 1)
        else:
            body = c.content
        parsed_bodies.append(body)
    parsed_nonws = len(re.sub(r"\s+", "", "".join(parsed_bodies)))
    coverage_pct = round(min(100.0, (parsed_nonws / source_nonws) * 100.0), 2) if source_nonws > 0 else 0.0

    # Check duplicate (document_id, scope_label, unit_label, part_index) keys
    seen_keys: set[tuple[str, str, str, int]] = set()
    duplicate_keys: list[str] = []
    for c in chunks:
        if c.doc_type == "general":
            k = (profile.doc_id, "", f"general:{c.chunk_index}", c.part_index)
        else:
            lbl = (c.unit_label or c.structural_ref or "").upper()
            k = (profile.doc_id, c.scope_label or "", lbl, int(c.part_index))
        if k in seen_keys:
            duplicate_keys.append(f"{k[1]}:{k[2]}#p{k[3]}")
        else:
            seen_keys.add(k)

    oversized = [
        {"chunk_index": c.chunk_index, "structural_ref": c.structural_ref, "chars": len(c.content)}
        for c in chunks
        if len(c.content) > max_chunk_chars
    ]
    prose_parents = [
        {"chunk_index": c.chunk_index, "structural_ref": c.structural_ref, "parent_title": c.parent_title}
        for c in chunks
        if _is_prose_parent_title(c.parent_title)
    ]

    failures: list[str] = []
    if not chunks:
        failures.append("Parser produced 0 chunks.")
    if coverage_pct < min_coverage_pct:
        failures.append(f"Coverage {coverage_pct:.2f}% is below minimum {min_coverage_pct:.1f}%.")
    if duplicate_keys:
        failures.append(f"Found {len(duplicate_keys)} duplicate chunk key(s): {duplicate_keys[:5]}")
    if oversized:
        failures.append(f"Found {len(oversized)} chunk(s) exceeding {max_chunk_chars} chars (max={max(x['chars'] for x in oversized)}).")
    if prose_parents:
        failures.append(f"Found {len(prose_parents)} prose-looking parent_title(s).")

    report: dict[str, Any] = {
        "document_id": profile.doc_id,
        "file": pdf_path.name,
        "doc_category": profile.doc_category,
        "chunk_count": len(chunks),
        "coverage_pct": coverage_pct,
        "max_chunk_chars": max((len(c.content) for c in chunks), default=0),
        "duplicate_keys": duplicate_keys,
        "oversized_chunks": oversized,
        "prose_parent_titles": prose_parents,
        "passed": len(failures) == 0,
        "failures": failures,
    }
    if raise_on_failure and failures:
        raise ChunkValidationError("; ".join(failures), report=report)
    return report


def parse_document_by_profile(pdf_path: Path, profile: DocumentProfile) -> list[ParsedChunk]:
    """Route statutory PDFs to parse_act_document and general PDFs to parse_general_document."""
    if profile.doc_category in ("constitution", "code", "act"):
        chunks = parse_act_document(pdf_path, profile)
        if chunks:
            return chunks
    return parse_general_document(pdf_path, profile)


def dry_run_parse(pdf_path: str | Path) -> dict[str, Any]:
    """Parse and validate a PDF without touching the database."""
    path = Path(pdf_path).resolve()
    validate_pdf_file(path)
    profile = detect_document_type(path)
    chunks = parse_document_by_profile(path, profile)
    return validate_parsed_chunks(path, profile, chunks, raise_on_failure=False)


# ============================================================================
# Chunker 2: Generic / Fallback Legal Document Parser
# ============================================================================

def parse_general_document(pdf_path: Path, profile: DocumentProfile) -> list[ParsedChunk]:
    """Parse general legal or policy PDF by page and semantic boundary chunks."""
    doc = None
    chunks: list[ParsedChunk] = []
    chunk_index = 0

    try:
        doc = _open_pdf_stream(pdf_path)
        for page_idx, page in enumerate(doc):
            pno = page_idx + 1
            text = clean_statutory_text(page.get_text(), page_num=pno)
            if not text:
                continue

            paragraphs = re.split(r"\n{2,}", text)
            current_block: list[str] = []
            current_len = 0

            for p in paragraphs:
                p = p.strip()
                if not p:
                    continue
                if current_len + len(p) > 800 and current_block:
                    block_content = "\n\n".join(current_block)
                    chunks.append(ParsedChunk(
                        chunk_index=chunk_index,
                        doc_type="general",
                        structural_ref=f"Page {pno} (Part {chunk_index + 1})",
                        unit_number=pno,
                        parent_number=pno,
                        parent_title=f"Page {pno}",
                        title=f"{profile.short_title} - Page {pno}",
                        content=block_content,
                        page=pno,
                        metadata={"doc_id": profile.doc_id, "page": pno},
                    ))
                    chunk_index += 1
                    current_block = [p]
                    current_len = len(p)
                else:
                    current_block.append(p)
                    current_len += len(p)

            if current_block:
                block_content = "\n\n".join(current_block)
                chunks.append(ParsedChunk(
                    chunk_index=chunk_index,
                    doc_type="general",
                    structural_ref=f"Page {pno} (Part {chunk_index + 1})",
                    unit_number=pno,
                    parent_number=pno,
                    parent_title=f"Page {pno}",
                    title=f"{profile.short_title} - Page {pno}",
                    content=block_content,
                    page=pno,
                    metadata={"doc_id": profile.doc_id, "page": pno},
                ))
                chunk_index += 1
    finally:
        if doc is not None:
            doc.close()

    return chunks


# ============================================================================
# Vectorization Pipeline (with NULL Fallback for FTS-only mode)
# ============================================================================

def embed_chunks(texts: list[str], batch_size: int = BATCH_SIZE) -> list[list[float] | None]:
    """Batch embed text chunks via OpenRouter; return [None]*len(texts) when OpenRouter returns 401/unavailable."""
    if not texts:
        return []

    api_key = os.getenv("OPENROUTER_API_KEY", OPENROUTER_API_KEY)
    if not api_key:
        print("\n[EMBED] OPENROUTER_API_KEY missing; falling back to NULL embeddings (FTS active).")
        return [None] * len(texts)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    all_embeddings: list[list[float] | None] = []
    total = len(texts)
    print(f"\n[EMBED] Generating 1536-dim embeddings for {total} chunks...")

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        payload = {
            "model": os.getenv("OPENROUTER_EMBEDDING_MODEL", MODEL_NAME),
            "input": batch,
            "dimensions": EMBEDDING_DIM,
        }

        batch_done = False
        for attempt in range(3):
            try:
                resp = requests.post(OPENROUTER_URL, json=payload, headers=headers, timeout=60)
                if resp.status_code == 200:
                    data = resp.json()["data"]
                    data_sorted = sorted(data, key=lambda x: x["index"])
                    all_embeddings.extend([item["embedding"] for item in data_sorted])
                    done = min(i + batch_size, total)
                    print(f"        [{done}/{total}] chunks embedded...")
                    batch_done = True
                    break
                elif resp.status_code in (401, 402, 403):
                    print(f"        [EMBED] OpenRouter unavailable (HTTP {resp.status_code}); falling back to NULL embeddings (FTS active).")
                    return [None] * total
                elif resp.status_code == 429:
                    print(f"        Rate limited, waiting 3s (attempt {attempt+1})...")
                    time.sleep(3)
                else:
                    if attempt == 2:
                        print(f"        [EMBED] OpenRouter error {resp.status_code}; falling back to NULL embeddings.")
                        return [None] * total
                    time.sleep(2)
            except Exception as e:
                if attempt == 2:
                    print(f"        [EMBED] OpenRouter request failed ({e}); falling back to NULL embeddings.")
                    return [None] * total
                time.sleep(2)

        if not batch_done:
            return [None] * total

    return all_embeddings


# ============================================================================
# Citation Graph Extraction (Legal Documents)
# ============================================================================

def extract_legal_citation_edges(
    chunks: list[ParsedChunk],
    profile: DocumentProfile,
) -> list[dict[str, Any]]:
    """Extract internal section references, schedules, and cross-act/constitutional citations."""
    edges: list[dict[str, Any]] = []
    unit_numbers = [c.unit_number for c in chunks if c.unit_number is not None]
    if not unit_numbers:
        return edges

    valid_units = set(unit_numbers)
    max_sec = max(unit_numbers)

    for c in chunks:
        if c.unit_number is None:
            continue
        src_num = c.unit_number
        text = c.content

        # 1. Intra-document section matches
        sec_matches = re.findall(
            r"(?:Section|Sections|Sec\.)\s*(\d{1,4}(?:\s*(?:,|or|and|/)\s*\d{1,4})*)",
            text,
            re.IGNORECASE,
        )
        target_secs = set()
        for m in sec_matches:
            for n in re.findall(r"\d{1,4}", m):
                tgt = int(n)
                if tgt != src_num and 1 <= tgt <= max_sec and tgt in valid_units:
                    target_secs.add(tgt)

        # 2. Schedule references
        sched_matches = re.findall(
            r"(?:Schedule|Schedules|Sched\.)\s*-?\s*(\d{1,2}(?:\s*(?:,|or|and|/)\s*\d{1,2})*)",
            text,
            re.IGNORECASE,
        )
        schedules = sorted({
            int(n) for m in sched_matches for n in re.findall(r"\d{1,2}", m)
            if 1 <= int(n) <= 50
        })

        # 3. Pinpoint citations (e.g., "sub-section (5) of Section 16")
        pinpoints = []
        for pm in re.finditer(
            r"sub-sections?\s*((?:\(\d{1,2}\)\s*(?:,|or|and)?\s*)+)of\s+Section\s+(\d{1,4})",
            text,
            re.IGNORECASE,
        ):
            target_sec_num = int(pm.group(2))
            for sub in re.findall(r"\(\d{1,2}\)", pm.group(1)):
                pinpoints.append(f"{target_sec_num}{sub}")

        # 4. Constitutional Article cross-references
        const_matches = re.findall(
            r"(?:Article|Art\.)\s*(\d{1,3})[^\n\.\;]*?(?:Constitution)",
            text,
            re.IGNORECASE,
        )
        target_const = {int(a) for a in const_matches if 1 <= int(a) <= 308}

        for tgt in sorted(target_secs):
            sec_pinpoints = [p for p in pinpoints if p.startswith(f"{tgt}(")]
            edges.append({
                "source_unit_number": src_num,
                "target_document_id": profile.doc_id,
                "target_unit_number": tgt,
                "relation_type": "refers_to_section",
                "scope": "INTRA_DOCUMENT",
                "metadata": {
                    "scope": "INTRA_DOCUMENT",
                    "relationship_label": f"Section {src_num} -> Section {tgt} (Within Same Document)",
                    "relationship_description": f"Section {src_num} refers internally within {profile.title} to Section {tgt}",
                    "source_document_title": profile.title,
                    "target_document_title": profile.title,
                    "pinpoint": sec_pinpoints,
                    "schedules": schedules,
                },
            })

        for tgt in sorted(target_const):
            edges.append({
                "source_unit_number": src_num,
                "target_document_id": "constitution",
                "target_unit_number": tgt,
                "relation_type": "cites_constitutional_article",
                "scope": "CROSS_DOCUMENT",
                "metadata": {
                    "scope": "CROSS_DOCUMENT",
                    "relationship_label": f"Section {src_num} -> Article {tgt} (Constitution of Nepal)",
                    "relationship_description": f"Section {src_num} of {profile.title} cites externally to Article {tgt} of The Constitution of Nepal, 2015",
                    "source_document_title": profile.title,
                    "target_document_title": "Constitution of Nepal, 2015",
                },
            })

    deduped: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for edge in edges:
        key = (
            profile.doc_id,
            int(edge["source_unit_number"]),
            str(edge["target_document_id"]),
            int(edge["target_unit_number"]),
        )
        if key not in deduped:
            deduped[key] = edge
        else:
            existing_meta = deduped[key].get("metadata", {})
            new_meta = edge.get("metadata", {})
            for list_field in ("pinpoint", "schedules"):
                merged = sorted(set(existing_meta.get(list_field, [])) | set(new_meta.get(list_field, [])))
                if merged:
                    existing_meta[list_field] = merged

    return list(deduped.values())


# ============================================================================
# User Vault Storage (Per-User Isolated, Unique UUIDs & Atomic Disk Persistence)
# ============================================================================

def _sanitize_display_filename(filename: str | None, fallback_stem: str) -> str:
    raw = filename or f"{fallback_stem}.pdf"
    base = Path(raw).name
    cleaned = re.sub(r"[\x00-\x1f\x7f<>:\"/\\|?*]+", "_", base).strip()
    if not cleaned:
        cleaned = f"{fallback_stem}.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned[:200]


def _atomic_persist_pdf(
    source_pdf_path: Path,
    base_storage_dir: Path,
    user_uuid: str,
    doc_uuid: str,
) -> tuple[Path, int]:
    """Copy PDF bytes atomically to <base_storage_dir>/<user_uuid>/<doc_uuid>.pdf with traversal verification."""
    resolved_base = base_storage_dir.resolve()
    user_dir = (resolved_base / user_uuid).resolve()
    if not user_dir.is_relative_to(resolved_base):
        raise ValueError("Invalid storage directory for user.")

    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (user_dir / f"{doc_uuid}.pdf").resolve()
    if not dest_path.is_relative_to(user_dir) or not dest_path.is_relative_to(resolved_base):
        raise ValueError("Invalid target PDF path.")

    fd, tmp_name = tempfile.mkstemp(prefix=f"{doc_uuid}_", suffix=".tmp", dir=str(user_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst_f, open(source_pdf_path, "rb") as src_f:
            while True:
                buf = src_f.read(65536)
                if not buf:
                    break
                dst_f.write(buf)
            dst_f.flush()
            os.fsync(dst_f.fileno())
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return dest_path, dest_path.stat().st_size


def save_to_user_vault(
    user_id: str,
    profile: DocumentProfile,
    chunks: list[ParsedChunk],
    embeddings: list[list[float] | None],
    citation_edges: list[dict[str, Any]],
    original_filename: str | None = None,
    file_size_bytes: int | None = None,
    storage_dir: str | Path | None = None,
    source_pdf_path: str | Path | None = None,
    storage_backend: str = "local",
) -> dict[str, Any]:
    """Persist a user's original PDF and its vector/FTS chunks and citation graph."""
    if storage_backend not in {"local", "supabase"}:
        raise ValueError("Unsupported user document storage backend.")
    try:
        user_uuid = str(uuid.UUID(str(user_id)))
    except ValueError as exc:
        raise ValueError("Invalid user_id UUID.") from exc

    doc_uuid = str(uuid.uuid4())
    display_filename = _sanitize_display_filename(original_filename, profile.doc_id)

    base_storage = Path(storage_dir or os.getenv("USER_VAULT_DIR", "user_vault_files")).resolve()
    persisted_path: Path | None = None
    remote_storage_path: str | None = None
    actual_size = int(file_size_bytes) if file_size_bytes is not None else 0

    if source_pdf_path is not None:
        src = Path(source_pdf_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Source PDF not found: {src}")
        if storage_backend == "supabase":
            from user_document_storage import upload_user_pdf

            content = src.read_bytes()
            remote_storage_path = upload_user_pdf(user_uuid, doc_uuid, content)
            if file_size_bytes is None:
                actual_size = len(content)
            storage_path_str = remote_storage_path
        else:
            persisted_path, disk_size = _atomic_persist_pdf(src, base_storage, user_uuid, doc_uuid)
            if file_size_bytes is None:
                actual_size = disk_size
            storage_path_str = str(persisted_path)
    else:
        if storage_backend == "supabase":
            raise ValueError("A source PDF is required for Supabase Storage.")
        user_dir = (base_storage / user_uuid).resolve()
        if not user_dir.is_relative_to(base_storage):
            raise ValueError("Invalid storage directory for user.")
        storage_path_str = str((user_dir / f"{doc_uuid}.pdf").resolve())

    conn = None
    cur = None

    try:
        conn = get_db_connection()
        conn.autocommit = False
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        print(f"\n[USER VAULT] Registering document '{profile.title}' ({doc_uuid}) for user {user_uuid}...")
        cur.execute(
            """
            INSERT INTO user_vault.user_documents (
                id, user_id, title, filename, file_size_bytes, storage_path, page_count, status, metadata
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id;
            """,
            (
                doc_uuid,
                user_uuid,
                profile.title,
                display_filename,
                actual_size,
                storage_path_str,
                profile.total_pages,
                "ready",
                json.dumps({
                    "doc_category": profile.doc_category,
                    "doc_id": profile.doc_id,
                    "act_number": profile.act_number,
                    "year_bs": profile.year_bs,
                    "year_ad": profile.year_ad,
                    "total_chunks": len(chunks),
                    "total_citation_edges": len(citation_edges),
                    "detected_markers": profile.detected_markers,
                }),
            ),
        )
        inserted_id = str(cur.fetchone()["id"])

        print(f"[USER VAULT] Ingesting {len(chunks)} chunks into user_vault.user_document_chunks (FTS trigger active)...")
        insert_chunk_sql = """
            INSERT INTO user_vault.user_document_chunks (
                document_id, user_id, chunk_index, page_number, content, metadata, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s);
        """
        chunk_rows = []
        for c, emb in zip(chunks, embeddings):
            meta = {
                "structural_ref": c.structural_ref,
                "unit_number": c.unit_number,
                "parent_number": c.parent_number,
                "parent_title": c.parent_title,
                "title": c.title,
                "doc_type": c.doc_type,
                "clause_count": c.clause_count,
                "sub_clause_count": c.sub_clause_count,
                "proviso_count": c.proviso_count,
            }
            chunk_rows.append((
                inserted_id,
                user_uuid,
                c.chunk_index,
                c.page,
                c.content,
                json.dumps(meta),
                str(emb) if emb is not None else None,
            ))
        psycopg2.extras.execute_batch(cur, insert_chunk_sql, chunk_rows, page_size=100)

        if citation_edges:
            print(f"[USER VAULT] Ingesting {len(citation_edges)} isolated citation edges into user_vault.user_citation_edges...")
            insert_edge_sql = """
                INSERT INTO user_vault.user_citation_edges (
                    user_id, document_id, source_unit_number, target_document_id,
                    target_unit_number, relation_type, scope, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """
            edge_rows = []
            for e in citation_edges:
                edge_rows.append((
                    user_uuid,
                    inserted_id,
                    e["source_unit_number"],
                    e["target_document_id"],
                    e["target_unit_number"],
                    e.get("relation_type", "refers_to_section"),
                    e.get("scope", "INTRA_DOCUMENT"),
                    json.dumps(e.get("metadata", {})),
                ))
            psycopg2.extras.execute_batch(cur, insert_edge_sql, edge_rows, page_size=100)

        conn.commit()

        return {
            "status": "success",
            "storage_target": "user_vault",
            "document_id": inserted_id,
            "title": profile.title,
            "filename": display_filename,
            "file_size_bytes": actual_size,
            "page_count": profile.total_pages,
            "storage_path": storage_path_str,
            "chunks_count": len(chunks),
            "citation_edges_count": len(citation_edges),
        }
    except Exception:
        if conn is not None:
            conn.rollback()
        if persisted_path is not None and persisted_path.exists():
            persisted_path.unlink(missing_ok=True)
        if remote_storage_path is not None:
            from user_document_storage import StorageError, delete_user_pdf

            try:
                delete_user_pdf(remote_storage_path, user_uuid)
            except StorageError:
                logger.exception("Could not remove a user PDF from Supabase Storage after failed ingestion.")
        raise
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()


def resolve_default_user_id() -> str:
    """Find the first active user ID or raise an error."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM app_users.users WHERE is_active = TRUE ORDER BY created_at ASC LIMIT 1;")
            row = cur.fetchone()
            if row:
                return str(row[0])
            raise ValueError("No active user found in app_users.users. Please create a user account first.")
    finally:
        conn.close()


# ============================================================================
# Main High-Level Upload Workflow
# ============================================================================

def upload_legal_document(
    pdf_path: str | Path,
    auto_confirm: bool = False,
    user_id: str | None = None,
    original_filename: str | None = None,
    file_size_bytes: int | None = None,
    storage_dir: str | Path | None = None,
    storage_backend: str = "local",
) -> dict[str, Any]:
    """End-to-end PDF validation, classification, chunking, graph extraction, and user_vault storage."""
    if storage_backend not in {"local", "supabase"}:
        raise ValueError("Unsupported user document storage backend.")
    path = Path(pdf_path).resolve()
    validate_pdf_file(path)

    target_user_id = user_id or resolve_default_user_id()

    print("\n" + "=" * 65)
    print("      USER VAULT LEGAL DOCUMENT UPLOADER & GRAPH BUILDER")
    print("=" * 65)
    print(f"Target File : {original_filename or path.name} ({path.stat().st_size / 1024:.1f} KB)")
    print(f"Target User : {target_user_id} (Isolated in user_vault)")

    # 1. Decision Engine
    print("\n[Step 1/5] Classifying document structure...")
    profile = detect_document_type(path)
    print(f"  * Detected Category : {profile.doc_category.upper()}")
    print(f"  * Document Title    : {profile.title}")
    print(f"  * Document Slug ID  : {profile.doc_id}")
    if profile.act_number:
        print(f"  * Act Number        : {profile.act_number}")
    if profile.year_bs or profile.year_ad:
        print(f"  * Enactment Year    : BS {profile.year_bs or 'N/A'} / AD {profile.year_ad or 'N/A'}")
    print(f"  * Classification    : {profile.confidence_score * 100:.0f}% confidence ({', '.join(profile.detected_markers)})")

    if not auto_confirm:
        confirm = input("\nProceed with chunking, graph extraction, and Supabase indexing? (y/N): ").strip().lower()
        if confirm != "y":
            print("Operation cancelled by user.")
            return {"status": "cancelled"}

    # 2. Tailored Legal Chunker
    print(f"\n[Step 2/5] Applying {profile.doc_category.upper()} chunking algorithm...")
    if profile.doc_category in ("constitution", "code", "act"):
        chunks = parse_act_document(path, profile)
        if not chunks:
            chunks = parse_general_document(path, profile)
    else:
        chunks = parse_general_document(path, profile)

    print(f"  * Extracted {len(chunks)} structural units")
    if not chunks:
        raise ValueError("Parser yielded 0 chunks. Document structure could not be parsed.")

    # 3. Citation Graph Extraction (for statutory/constitutional documents)
    citation_edges: list[dict[str, Any]] = []
    if profile.doc_category in ("act", "code", "constitution"):
        print("\n[Step 3/5] Extracting legal citation graph edges...")
        citation_edges = extract_legal_citation_edges(chunks, profile)
        intra_count = sum(1 for e in citation_edges if e["scope"] == "INTRA_DOCUMENT")
        cross_count = sum(1 for e in citation_edges if e["scope"] == "CROSS_DOCUMENT")
        print(f"  * Extracted {len(citation_edges)} legal connections ({intra_count} intra-Act, {cross_count} cross-Act/Constitutional)")
    else:
        print("\n[Step 3/5] Non-statutory document; skipping statutory citation graph.")

    # 4. Batch Vectorization (with graceful NULL fallback if OpenRouter unavailable)
    print(f"\n[Step 4/5] Vectorizing with {MODEL_NAME}...")
    chunk_texts = [f"{c.title}\n\n{c.content}" for c in chunks]
    embeddings = embed_chunks(chunk_texts)

    # 5. User Vault Ingestion
    print("\n[Step 5/5] Ingesting into user_vault tables in Supabase...")
    result = save_to_user_vault(
        user_id=target_user_id,
        profile=profile,
        chunks=chunks,
        embeddings=embeddings,
        citation_edges=citation_edges,
        original_filename=original_filename or path.name,
        file_size_bytes=file_size_bytes if file_size_bytes is not None else path.stat().st_size,
        storage_dir=storage_dir,
        source_pdf_path=path,
        storage_backend=storage_backend,
    )

    print("\n" + "=" * 65)
    print("  USER VAULT UPLOAD, FTS/VECTOR INDEXING & GRAPH COMPLETE!")
    print(f"  Document '{profile.title}' is stored privately for user {target_user_id}.")
    print(f"  Chunks: {len(chunks)} | Citation Edges: {len(citation_edges)}")
    print("=" * 65 + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description="Upload, classify, chunk, graph, and vectorize legal documents into user_vault.")
    parser.add_argument("pdf_path", type=str, help="Path to the PDF file to upload")
    parser.add_argument("--yes", "-y", action="store_true", help="Auto-confirm without prompting")
    parser.add_argument("--user-id", type=str, default=None, help="User ID for isolated User Vault association")
    args = parser.parse_args()

    upload_legal_document(args.pdf_path, auto_confirm=args.yes, user_id=args.user_id)


if __name__ == "__main__":
    main()
