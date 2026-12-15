"""
nkp_scraper.py -- Standalone Nepal Kanoon Patrika (nkp.gov.np) scraper,
legal-English translator, and clean PDF generator.

Outputs (all local inside case-scrape/output/, gitignored):
  - output/raw_json/nkp_<id>.json        (verbatim Nepali scraped metadata + paragraphs)
  - output/english_json/nkp_<id>_en.json (structured Legal English translation)
  - output/pdfs/NKP_<decision_no>_id<id>.pdf (formatted English PDF for reading/ingestion)
  - output/index.json                    (catalog of all scraped cases)

Examples:
  # 1. Scrape the latest 5 decisions (raw Nepali JSON only):
  python case-scrape/nkp_scraper.py --latest 5

  # 2. Scrape specific NKP page IDs, translate to Legal English, and generate PDFs:
  python case-scrape/nkp_scraper.py --ids 10612 10613 --translate --pdf

  # 3. Scrape an ID range with a polite 2s delay:
  python case-scrape/nkp_scraper.py --start 10610 --end 10616 --delay 2.0 --translate --pdf
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

BASE_URL = "https://nkp.gov.np"
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR / "output"
RAW_JSON_DIR = OUTPUT_DIR / "raw_json"
EN_JSON_DIR = OUTPUT_DIR / "english_json"
PDF_DIR = OUTPUT_DIR / "pdfs"
RAW_PDF_DIR = OUTPUT_DIR / "raw_pdfs"
INDEX_PATH = OUTPUT_DIR / "index.json"

# Allow importing backend/document_categorizer.py for consistent Lexi category tagging
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
try:
    from document_categorizer import categorize_document as _categorize_doc
except Exception:
    _categorize_doc = None

# Load backend/.env (and optional case-scrape/.env) for OPENROUTER_API_KEY
load_dotenv(REPO_ROOT / "backend" / ".env")
load_dotenv(SCRIPT_DIR / ".env", override=True)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_SESSION = requests.Session()
_SESSION.headers.update(
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        ),
        "Accept-Language": "ne-NP,ne;q=0.9,en-US;q=0.8,en;q=0.7",
    }
)


def _to_ascii_digits(text: str) -> str:
    return (text or "").translate(_DEVANAGARI_DIGITS)


def _safe_slug(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text or "").strip("_")
    return slug[:max_len] or "case"


def discover_latest_ids(limit: int) -> list[int]:
    """Fetch https://nkp.gov.np/ homepage and return the latest unique full_detail/<id> numbers."""
    resp = _SESSION.get(f"{BASE_URL}/", timeout=25)
    resp.raise_for_status()
    ids = sorted({int(m) for m in re.findall(r"full_detail/(\d+)", resp.text)}, reverse=True)
    return ids[: max(1, limit)]


def discover_most_viewed_ids() -> list[int]:
    """Fetch the 'धेरै हेरिएका नजिरहरु' (Most Viewed Precedents) IDs from https://nkp.gov.np/."""
    resp = _SESSION.get(f"{BASE_URL}/", timeout=25)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    soup = BeautifulSoup(resp.text, "lxml")

    heading = next(
        (h for h in soup.select("h1, h2, h3, h4") if "धेरै हेरिएका" in h.get_text()),
        None,
    )
    container = heading.parent if heading and heading.parent else soup
    ids: list[int] = []
    for a in container.find_all("a", href=True):
        m = re.search(r"full_detail/(\d+)", a["href"])
        if m:
            pid = int(m.group(1))
            if pid not in ids:
                ids.append(pid)
    return ids


def scrape_nkp_case(page_id: int) -> dict[str, Any] | None:
    """Fetch and parse a single https://nkp.gov.np/full_detail/<page_id> page."""
    url = f"{BASE_URL}/full_detail/{page_id}"
    resp = _SESSION.get(url, timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"

    soup = BeautifulSoup(resp.text, "lxml")
    section = soup.select_one("div.col-md-8.para-sections")
    if not section:
        return None

    title_el = section.select_one("h1.post-title")
    raw_title = title_el.get_text(" ", strip=True) if title_el else ""
    if not raw_title:
        return None

    meta_el = section.select_one("div.post-meta")
    raw_meta = meta_el.get_text(" ", strip=True) if meta_el else ""

    # Extract decision number (e.g. निर्णय नं. ११५१६ -> 11516)
    dec_match = re.search(r"निर्णय\s*नं\.?\s*([०-९0-9]+)", raw_title)
    decision_no = _to_ascii_digits(dec_match.group(1)) if dec_match else ""

    # Extract decision date BS (e.g. २०८०/११/०२ or २०८०।११।०२)
    date_match = re.search(r"([०-९0-9]{4}[/।.-][०-९0-9]{1,2}[/।.-][०-९0-9]{1,2})", raw_meta)
    decision_date_bs = _to_ascii_digits(date_match.group(1)).replace("।", "/") if date_match else ""

    # Extract live NKP view count from post-meta (appears right after decision date)
    meta_without_date = raw_meta[date_match.end():] if date_match else raw_meta
    views_match = re.search(r"([०-९0-9]+)", meta_without_date)
    view_count = int(_to_ascii_digits(views_match.group(1))) if views_match else 0

    # Extract Volume / Year / Month / Issue if present in the section text
    header_text = section.get_text("\n", strip=True)[:800]
    vol_match = re.search(r"भाग\s*[:ः]?\s*([०-९0-9]+)", header_text)
    year_match = re.search(r"साल\s*[:ः]?\s*([०-९0-9]{4})", header_text)
    issue_match = re.search(r"अ[ंङ्क]+क\s*[:ः]?\s*([०-९0-9]+)", header_text)

    paragraphs: list[str] = []
    for p in section.find_all("p"):
        txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if txt and txt != "\xa0":
            paragraphs.append(txt)

    if not paragraphs:
        return None

    return {
        "nkp_page_id": page_id,
        "source_url": url,
        "decision_no": decision_no,
        "raw_title_ne": raw_title,
        "raw_meta_ne": raw_meta,
        "volume_bs": _to_ascii_digits(vol_match.group(1)) if vol_match else "",
        "year_bs": _to_ascii_digits(year_match.group(1)) if year_match else "",
        "issue_bs": _to_ascii_digits(issue_match.group(1)) if issue_match else "",
        "decision_date_bs": decision_date_bs,
        "view_count": view_count,
        "paragraph_count": len(paragraphs),
        "paragraphs_ne": paragraphs,
        "full_text_ne": "\n\n".join(paragraphs),
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


_GEMINI_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


def _call_llm_json(
    prompt: str,
    *,
    system_prompt: str | None = None,
    max_tokens: int = 16384,
    temperature: float = 0.1,
) -> str:
    """Call OpenRouter API using OPENROUTER_API_KEY from backend/.env (or case-scrape/.env)."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set in backend/.env or case-scrape/.env."
        )
    model = (
        os.getenv("NKP_TRANSLATE_MODEL")
        or os.getenv("OPENROUTER_MODEL")
        or "nvidia/nemotron-3-ultra-550b-a55b:free"
    ).strip()
    sys_msg = system_prompt or (
        "You are an expert Nepali-to-English legal translator specializing in "
        "Supreme Court of Nepal (Nepal Kanoon Patrika) judgments. "
        "Return ONLY valid JSON matching the requested schema. "
        "Never invent facts, statutes, dates, or decision numbers."
    )
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=180,
    )
    if not resp.ok:
        raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {data}")
    content = (choices[0].get("message") or {}).get("content")
    text = str(content or "").strip()
    if not text:
        raise RuntimeError(f"OpenRouter returned empty content (finish_reason={choices[0].get('finish_reason')})")
    return text


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    return json.loads(cleaned)


def _build_case_chunks(en_case: dict[str, Any]) -> list[dict[str, Any]]:
    """Build clean, pre-structured RAG chunks directly from the translated case schema."""
    cite = en_case.get("citation_label") or f"NKP Decision No. {en_case.get('decision_no', '')}".strip()
    header = (
        f"Case: {en_case.get('case_title', '')}\n"
        f"Citation: {cite}\n"
        f"Subject: {en_case.get('subject', '')}\n"
        f"Court & Bench: {en_case.get('court_and_bench', '')}\n"
        f"Decision Date (BS): {en_case.get('decision_date_bs', '')}\n"
        f"Statutes Cited: {', '.join(en_case.get('statutes_cited') or [])}"
    ).strip()

    chunks: list[dict[str, Any]] = []
    ratio_lines = "\n".join(f"- {r}" for r in (en_case.get("ratio_decidendi") or []) if str(r).strip())
    chunks.append(
        {
            "section_type": "ratio_decidendi",
            "structural_ref": f"{cite} — Ratio Decidendi",
            "content": f"{header}\n\nLegal Principles (Ratio Decidendi / Siddhanta):\n{ratio_lines or 'See holding.'}",
        }
    )

    issues_lines = "\n".join(f"- {i}" for i in (en_case.get("issues") or []) if str(i).strip())
    facts_text = str(en_case.get("facts_summary") or "").strip()
    if facts_text or issues_lines:
        chunks.append(
            {
                "section_type": "facts_and_issues",
                "structural_ref": f"{cite} — Facts & Issues",
                "content": (
                    f"{header}\n\n"
                    f"Material Facts:\n{facts_text or 'Not specified.'}\n\n"
                    f"Legal Issues:\n{issues_lines or 'See reasoning.'}"
                ),
            }
        )

    holding_text = str(en_case.get("court_reasoning_and_holding") or "").strip()
    if holding_text:
        chunks.append(
            {
                "section_type": "reasoning_and_holding",
                "structural_ref": f"{cite} — Reasoning & Holding",
                "content": f"{header}\n\nCourt's Reasoning & Final Holding:\n{holding_text}",
            }
        )
    return chunks


def _enrich_case_schema(en_case: dict[str, Any]) -> dict[str, Any]:
    """Attach Lexi Nepal ingestion schema fields (doc_type, category, citation_label, chunks)."""
    dec_no = en_case.get("decision_no") or ""
    pub_year_bs = en_case.get("nkp_publication_year_bs") or en_case.get("year_bs") or ""
    citation_label = f"NKP Decision No. {dec_no}" if dec_no else f"NKP ID {en_case.get('nkp_page_id')}"
    if pub_year_bs:
        citation_label += f" (NKP {pub_year_bs} BS)"

    category = "general_law"
    if _categorize_doc is not None:
        cat_info = _categorize_doc(
            title=f"{en_case.get('case_title', '')} {en_case.get('subject', '')}",
            summary=" ".join(en_case.get("statutes_cited") or []) + " " + " ".join(en_case.get("ratio_decidendi") or []),
            doc_category="case_law",
        )
        category = (
            getattr(cat_info, "category", None)
            or (cat_info.get("category") if isinstance(cat_info, dict) else None)
            or "general_law"
        )

    enriched = {
        "schema_version": "lexi_case_v1",
        "doc_type": "case_law",
        "category": category,
        "citation_label": citation_label,
        "nkp_publication_year_bs": pub_year_bs,
        **en_case,
    }
    enriched["chunks"] = _build_case_chunks(enriched)
    return enriched


_NEPALI_PHONE_RE = re.compile(r"\b(?:\+977[- ]?)?(?:9[78]\d{8}|01[- ]?\d{7})\b")
_CITIZENSHIP_ID_RE = re.compile(
    r"\b(citizenship\s*(?:certificate\s*)?(?:no\.?|number)\s*[:#]?\s*)[\d/.-]+",
    re.I,
)
_VICTIM_LOC_RE = re.compile(
    r"((?:victim|minor|complainant|deceased|she|her)[^.]{0,80}?\b(?:residing\s+in|resident\s+of|at\s+her\s+home\s+in|from)\s+)([^.,;\n]+?(?:Ward\s+No\.?\s*\d+|Municipality-\d+|VDC-\d+|Tole)[^.,;\n]*)",
    re.I,
)
_SENSITIVE_SUBJECT_RE = re.compile(
    r"\b(?:rape|sexual\s+abuse|sexual\s+assault|minor|juvenile|child\s+marriage|human\s+trafficking|domestic\s+violence|jabarjasti\s+karani)\b",
    re.I,
)
_EDITORIAL_NOTICE_MARKERS = (
    "हटाइएको",
    "सम्पादन तथा प्रकाशन समिति",
    "सम्पादन समिति",
    "सम्पादक मण्डल",
    "पुनरावलोकनको निस्सा प्रदान",
    "पुनरावलोकनको अनुमती प्रदान",
    "पुनरावलोकनको लागि निस्सा",
    "विचाराधीन रहेकोले",
    "विचाराधीन अवस्थामा रहेको",
    "विचाराधिन अवस्थामा रहेको",
    "Web Portal र छपाईको अंकमा नराख्ने",
)


def is_editorial_notice_only(case_data: dict[str, Any]) -> bool:
    """Return True if an NKP page is only a short Editorial Committee review notice rather than a full judgment."""
    text = str(case_data.get("full_text_ne") or "").strip()
    if len(text) < 400:
        return True
    if len(text) < 2000 and any(marker in text for marker in _EDITORIAL_NOTICE_MARKERS):
        return True
    return False


def _sanitize_english_string(text: str, *, is_sensitive: bool) -> str:
    """Deterministically strip phone numbers, ID numbers, and (for sensitive cases) victim ward/village addresses."""
    if not text:
        return text
    cleaned = _NEPALI_PHONE_RE.sub("[Phone Number Redacted]", text)
    cleaned = _CITIZENSHIP_ID_RE.sub(r"\1[ID Number Redacted]", cleaned)
    if is_sensitive:
        cleaned = _VICTIM_LOC_RE.sub(r"\1[Location Redacted]", cleaned)
    return cleaned


def _sanitize_english_pii(en_case: dict[str, Any]) -> dict[str, Any]:
    """Post-translation deterministic PII scrubber across all English fields before saving/rendering."""
    title_subj = f"{en_case.get('case_title', '')} {en_case.get('subject', '')}"
    is_sensitive = bool(en_case.get("victim_privacy_redacted")) or bool(_SENSITIVE_SUBJECT_RE.search(title_subj))
    if is_sensitive:
        en_case["victim_privacy_redacted"] = True

    for key in ("case_title", "subject", "facts_summary", "court_reasoning_and_holding"):
        val = en_case.get(key)
        if isinstance(val, str):
            en_case[key] = _sanitize_english_string(val, is_sensitive=is_sensitive)

    for list_key in ("ratio_decidendi", "issues"):
        vals = en_case.get(list_key)
        if isinstance(vals, list):
            en_case[list_key] = [
                _sanitize_english_string(v, is_sensitive=is_sensitive) if isinstance(v, str) else v
                for v in vals
            ]
    return en_case


def _extract_case_brief_and_pii(case_data: dict[str, Any]) -> dict[str, Any]:
    """Agent 1 (Extractor & Privacy Pre-Scanner): Extract exact PII to redact, posture, directives, dates, statutes."""
    source_text = case_data["full_text_ne"][:120000]
    prompt = f"""Analyze this Supreme Court of Nepal (NKP) judgment in Nepali and extract a compact JSON brief BEFORE translation.

STANDARD LEGAL CITATION & PRIVACY POLICY:
- Flag in `protected_entities` EVERY exact Nepali string that identifies:
  1. ANY minor / child under age 18 (whether victim, witness, or juvenile accused) — include full name, first name if unique, and any alias/nickname (उर्फ ...).
  2. ANY victim (living or deceased) and their relatives/family members/complainants in sexual offences, rape (जबर्जस्ती करणी), murder combined with rape/sexual assault, human trafficking, domestic violence, child marriage, or any case where NKP uses a pseudonym (परिवर्तित नाम ...).
  3. Specific victim/minor residential addresses (municipality + ward number, village/tole/house), schools, ALL personal phone/mobile numbers (in ANY case), and ALL citizenship/passport numbers (in ANY case).
- Do NOT flag Supreme Court Judges, advocates, government offices, statutes, or adult party names openly published by NKP in standard civil/writ cases.

Return STRICT JSON with exactly these keys:
{{
  "is_privacy_sensitive": true,
  "protected_entities": [
    {{"nepali_text": "exact Nepali string from text", "replacement": "the Minor / the Minor Victim / the Victim / the Victim's Relative / [Location Redacted]", "reason": "minor_under_18 | protected_victim | victim_relative | sensitive_address"}}
  ],
  "procedural_posture": "final_judgment | interim_order | notice_order | remand",
  "procedural_posture_note": "1-sentence summary of the exact procedural posture and final order of the Supreme Court",
  "directive_order_count": 0,
  "key_dates_bs": ["YYYY/MM/DD (brief label of what happened on this date)"],
  "statutes_in_nepali": ["Exact Nepali Act / Rule / Code name and Section numbers cited"]
}}

SOURCE TITLE: {case_data.get('raw_title_ne')}
DECISION DATE (BS): {case_data.get('decision_date_bs')}
SOURCE TEXT (NEPALI):
{source_text}
"""
    sys_prompt = (
        "You are a Nepali legal privacy and metadata extraction specialist. "
        "Your ONLY job is to accurately identify protected minors/victims to redact, "
        "exact procedural posture, directive counts, key dates, and statutes from Nepali court judgments. "
        "Return ONLY valid JSON."
    )
    for attempt in range(2):
        try:
            raw = _call_llm_json(prompt, system_prompt=sys_prompt, max_tokens=4096, temperature=0.0)
            return _extract_json_block(raw)
        except Exception:
            if attempt == 0:
                time.sleep(1.5)
    return {
        "is_privacy_sensitive": False,
        "protected_entities": [],
        "procedural_posture": "unknown",
        "procedural_posture_note": "",
        "directive_order_count": 0,
        "key_dates_bs": [],
        "statutes_in_nepali": [],
    }


def _redact_nepali_text(text: str, protected_entities: list[dict[str, Any]]) -> tuple[str, int]:
    """Deterministically replace identified minor/victim PII in Nepali text before translation."""
    redacted = text
    count = 0
    # Longest strings first so full names replace before partial names/aliases
    cleaned_entities = sorted(
        (
            e for e in (protected_entities or [])
            if isinstance(e, dict) and len(str(e.get("nepali_text") or "").strip()) >= 3
        ),
        key=lambda e: len(str(e.get("nepali_text") or "").strip()),
        reverse=True,
    )
    for ent in cleaned_entities:
        needle = str(ent["nepali_text"]).strip()
        repl = str(ent.get("replacement") or "Protected Person").strip()
        if needle in redacted:
            redacted = redacted.replace(needle, f"[{repl}]")
            count += 1
    return redacted, count


def translate_case_to_english(case_data: dict[str, Any]) -> dict[str, Any]:
    """Two-agent pipeline: Agent 1 (Extractor + Deterministic Redaction) -> Agent 2 (Focused Legal Translator)."""
    # Agent 1: Extract PII, procedural posture, directive count, key dates, and statutes
    print("  [AGENT 1] Extracting legal brief & scanning for minor/victim PII...")
    brief = _extract_case_brief_and_pii(case_data)
    redacted_text, redaction_hits = _redact_nepali_text(
        case_data["full_text_ne"][:120000],
        brief.get("protected_entities") or [],
    )
    if redaction_hits > 0:
        print(f"  [PRIVACY] Deterministically pre-redacted {redaction_hits} protected entity string(s) before translation.")

    pub_year_bs = case_data.get("nkp_publication_year_bs") or case_data.get("year_bs") or ""
    checklist_json = json.dumps(
        {
            "procedural_posture": brief.get("procedural_posture"),
            "procedural_posture_note": brief.get("procedural_posture_note"),
            "directive_order_count": brief.get("directive_order_count"),
            "key_dates_bs": brief.get("key_dates_bs"),
            "statutes_in_nepali": brief.get("statutes_in_nepali"),
            "is_privacy_sensitive": brief.get("is_privacy_sensitive"),
        },
        ensure_ascii=False,
        indent=2,
    )

    # Agent 2: Focused Legal Translator on pre-redacted text + verified Stage-1 brief
    print("  [AGENT 2] Translating pre-redacted judgment to Legal English...")
    prompt = f"""Translate and structure the following pre-redacted Supreme Court of Nepal (Nepal Kanoon Patrika) judgment into publication-grade Legal English.

STAGE-1 VERIFIED LEGAL BRIEF (MUST RESPECT):
{checklist_json}

RULES:
1. EXACT METADATA, DATES & SPELLING:
   - NKP Decision No.: {case_data.get('decision_no')}
   - NKP Publication Year (BS): {pub_year_bs} (Volume {case_data.get('volume_bs')}, Issue {case_data.get('issue_bs')}) — journal publication year, NOT decision year.
   - Decision Date (BS): {case_data.get('decision_date_bs')} — Preserve every date and what exact procedural event occurred on that date (e.g., filing vs. joinder vs. decision).
   - Transliterate Nepali party/judge surnames accurately (e.g., महर्जन = Maharjan, डंगोल = Dangol, फुयाल = Phuyal).

2. PRIVACY (STANDARD LEGAL CITATION MODE):
   - Keep all pre-redacted placeholders ([the Minor], [the Minor Victim], [the Victim], etc.) cleanly anonymized in English; NEVER re-introduce or guess any minor/victim real name or alias.
   - If any minor (<18) or protected victim/relative name remains anywhere in the text, anonymize it with a clear role label.
   - Keep Supreme Court Judges, statutes, government bodies, advocates, and adult civil/writ party names openly published by NKP intact.

3. NEPALI LEGAL TERMINOLOGY & SUB-CLAUSE PRECISION:
   - "मुलुकी ऐन, अ.बं. <N>" -> "Muluki Ain (2020 BS), Chapter on Court Management (Adalati Bandobasta), No. <N>" (NEVER "Muluki Criminal Procedure Code").
   - "मुलुकी फौजदारी कार्यविधि संहिता, २०७४" -> "Muluki Criminal Procedure Code, 2074 (2017)".
   - "सम्पत्ति शुद्धीकरण" -> "Money Laundering".
   - "उत्प्रेषण" -> "Writ of Certiorari"; "परमादेश" -> "Writ of Mandamus"; "बन्दीप्रत्यक्षीकरण" -> "Writ of Habeas Corpus"; "प्रतिषेध" -> "Writ of Prohibition".
   - "बकसपत्र" -> "Deed of Gift"; "मानाचामल" -> "Alimony / Maintenance"; "बकपत्र" -> "deposition"; "जाहेरी दरखास्त" -> "First Information Report (FIR)".
   - Translate Nepali sub-clauses (क), (ख), (ग), (घ), (ङ) as (a), (b), (c), (d), (e) — NEVER "(k)" for "(क)".

4. COMPLETENESS & PROCEDURAL POSTURE:
   - Match the exact `procedural_posture` from the Stage-1 brief (final verdict vs. interim/notice order).
   - If `directive_order_count` > 0, include ALL {brief.get('directive_order_count', 0)} numbered directive orders completely.
   - Include all statutes and precedents cited by the Court; never invent anything not in the text.

Return STRICT JSON with exactly these keys:
{{
  "case_title": "Petitioner vs. Respondent (formal English title; keep protected/minor/victim names anonymized)",
  "subject": "Legal subject / matter in English",
  "victim_privacy_redacted": {str(bool(brief.get("is_privacy_sensitive") or redaction_hits > 0)).lower()},
  "court_and_bench": "e.g. Supreme Court of Nepal, Joint Bench",
  "judges": ["Hon. Justice ..."],
  "case_number": "Writ/Appeal/Case number if stated",
  "statutes_cited": ["Exact English Act / Constitution Article or Section (with original Nepali name in parentheses if helpful)"],
  "ratio_decidendi": ["Key legal principle / Siddhanta 1", "Key legal principle 2"],
  "facts_summary": "Thorough English translation/summary of the material facts and procedural history",
  "issues": ["Core legal issue(s) framed by the Court"],
  "court_reasoning_and_holding": "Complete English translation of the Court's analysis, cited precedents, interpretation of law, and exact final order / ALL numbered directives"
}}

SOURCE TITLE: {case_data.get('raw_title_ne')}
SOURCE META: {case_data.get('raw_meta_ne')}
SOURCE URL: {case_data.get('source_url')}

PRE-REDACTED JUDGMENT TEXT (NEPALI):
{redacted_text}
"""
    last_err: Exception | None = None
    translated: dict[str, Any] | None = None
    for attempt in range(2):
        try:
            raw_out = _call_llm_json(prompt)
            translated = _extract_json_block(raw_out)
            break
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(2.0)
    if translated is None:
        raise last_err or RuntimeError("Translation failed")
    base_en = {
        "nkp_page_id": case_data["nkp_page_id"],
        "source_url": case_data["source_url"],
        "decision_no": case_data.get("decision_no", ""),
        "volume_bs": case_data.get("volume_bs", ""),
        "nkp_publication_year_bs": pub_year_bs,
        "year_bs": pub_year_bs,
        "issue_bs": case_data.get("issue_bs", ""),
        "decision_date_bs": case_data.get("decision_date_bs", ""),
        "raw_title_ne": case_data.get("raw_title_ne", ""),
        "stage1_brief": {
            "procedural_posture": brief.get("procedural_posture"),
            "directive_order_count": brief.get("directive_order_count"),
            "redacted_entity_count": redaction_hits,
        },
        **translated,
        "translated_at": datetime.now(timezone.utc).isoformat(),
    }
    base_en = _sanitize_english_pii(base_en)
    return _enrich_case_schema(base_en)


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def render_english_pdf(en_case: dict[str, Any], out_path: Path) -> None:
    """Render a clean, chunk-friendly, multi-page Legal English PDF using PyMuPDF Story (no tables)."""
    judges_html = ", ".join(_esc(j) for j in (en_case.get("judges") or [])) or "Not specified"
    statutes_li = "".join(
        f"<li>{_esc(s)}</li>" for s in (en_case.get("statutes_cited") or []) if str(s).strip()
    )
    ratio_li = "".join(
        f"<li>{_esc(r)}</li>" for r in (en_case.get("ratio_decidendi") or []) if str(r).strip()
    )
    issues_li = "".join(
        f"<li>{_esc(i)}</li>" for i in (en_case.get("issues") or []) if str(i).strip()
    )

    nkp_cite_parts = []
    if en_case.get("decision_no"):
        nkp_cite_parts.append(f"NKP Decision No. {en_case['decision_no']}")
    if en_case.get("year_bs"):
        nkp_cite_parts.append(f"Year {en_case['year_bs']} BS")
    if en_case.get("volume_bs"):
        nkp_cite_parts.append(f"Vol. {en_case['volume_bs']}")
    if en_case.get("issue_bs"):
        nkp_cite_parts.append(f"Issue {en_case['issue_bs']}")
    nkp_citation = " | ".join(nkp_cite_parts) or f"NKP ID {en_case['nkp_page_id']}"

    def _paras(text: str) -> str:
        blocks = [b.strip() for b in str(text or "").split("\n\n") if b.strip()]
        return "".join(f"<p>{_esc(b)}</p>" for b in blocks) or "<p>Not provided.</p>"

    html_doc = f"""
    <html>
    <head>
      <style>
        body {{ font-family: sans-serif; font-size: 10.5pt; line-height: 1.5; color: #1a1a1a; }}
        .kicker {{ font-size: 8.5pt; color: #7a5c2e; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }}
        h1 {{ font-size: 15.5pt; margin: 0 0 6px 0; color: #111; }}
        .subtitle {{ font-size: 10pt; color: #444; margin-bottom: 12px; }}
        .meta-box {{ background-color: #f6f4ef; border: 1px solid #d8d4cc; padding: 10px 12px; margin-bottom: 14px; font-size: 9.5pt; line-height: 1.55; }}
        .meta-line {{ margin: 0 0 3px 0; }}
        .meta-line:last-child {{ margin-bottom: 0; }}
        .meta-lbl {{ font-weight: bold; color: #333; }}
        h2 {{ font-size: 11.5pt; color: #1f2937; border-bottom: 1px solid #d8d4cc; padding-bottom: 3px; margin-top: 14px; margin-bottom: 6px; }}
        p {{ margin: 0 0 8px 0; text-align: justify; }}
        ul {{ margin: 4px 0 10px 18px; padding: 0; }}
        li {{ margin-bottom: 5px; }}
        .footer-note {{ margin-top: 16px; padding-top: 8px; border-top: 1px solid #e5e5e5; font-size: 8.5pt; color: #666; }}
      </style>
    </head>
    <body>
      <div class="kicker">Nepal Kanoon Patrika (NKP) — Translated Supreme Court Precedent</div>
      <h1>{_esc(en_case.get("case_title") or en_case.get("raw_title_ne"))}</h1>
      <div class="subtitle">{_esc(nkp_citation)}</div>

      <div class="meta-box">
        <div class="meta-line"><span class="meta-lbl">Subject / Matter:</span> {_esc(en_case.get("subject"))}</div>
        <div class="meta-line"><span class="meta-lbl">Category:</span> {_esc(en_case.get("category") or "general_law")}</div>
        <div class="meta-line"><span class="meta-lbl">Court &amp; Bench:</span> {_esc(en_case.get("court_and_bench"))}</div>
        <div class="meta-line"><span class="meta-lbl">Judges:</span> {judges_html}</div>
        <div class="meta-line"><span class="meta-lbl">Case / Writ No.:</span> {_esc(en_case.get("case_number") or "Not specified")}</div>
        <div class="meta-line"><span class="meta-lbl">Decision Date (BS):</span> {_esc(en_case.get("decision_date_bs") or "Not specified")}</div>
        <div class="meta-line"><span class="meta-lbl">Official NKP Source:</span> {_esc(en_case.get("source_url"))}</div>
      </div>

      <h2>1. Legal Principles (Ratio Decidendi / Siddhanta)</h2>
      <ul>{ratio_li or "<li>Not explicitly separated in judgment.</li>"}</ul>

      <h2>2. Statutes &amp; Constitutional Provisions Cited</h2>
      <ul>{statutes_li or "<li>None explicitly listed.</li>"}</ul>

      <h2>3. Material Facts &amp; Background</h2>
      {_paras(en_case.get("facts_summary", ""))}

      <h2>4. Legal Issues Framed</h2>
      <ul>{issues_li or "<li>See reasoning below.</li>"}</ul>

      <h2>5. Court's Reasoning &amp; Final Holding</h2>
      {_paras(en_case.get("court_reasoning_and_holding", ""))}

      <div class="footer-note">
        Translated from official Nepal Kanoon Patrika record ({_esc(en_case.get("source_url"))}).
        Verify against the original Nepali NKP publication for authoritative legal citation.
      </div>
    </body>
    </html>
    """

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (42, 42, -42, -42)
    story = fitz.Story(html=html_doc)
    writer = fitz.DocumentWriter(str(out_path))
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()


def _find_devanagari_font_dir() -> tuple[Path, str, str] | None:
    """Locate a local Devanagari TrueType font (Windows Nirmala/Mangal or case-scrape/fonts)."""
    candidates = [
        (SCRIPT_DIR / "fonts", "NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-Bold.ttf"),
        (Path(r"C:\Windows\Fonts"), "Nirmala.ttf", "NirmalaB.ttf"),
        (Path(r"C:\Windows\Fonts"), "mangal.ttf", "mangalb.ttf"),
    ]
    for folder, regular, bold in candidates:
        if (folder / regular).is_file():
            bold_name = bold if (folder / bold).is_file() else regular
            return folder, regular, bold_name
    return None


def render_nepali_raw_pdf(case_data: dict[str, Any], out_path: Path) -> None:
    """Render the original verbatim Nepali (Devanagari) NKP judgment into a clean PDF."""
    font_info = _find_devanagari_font_dir()
    if not font_info:
        raise RuntimeError(
            "No Devanagari TrueType font found. Place NotoSansDevanagari-Regular.ttf in case-scrape/fonts/."
        )
    font_dir, reg_font, bold_font = font_info

    paras_html = "".join(f"<p>{_esc(p)}</p>" for p in (case_data.get("paragraphs_ne") or []))
    meta_parts = []
    if case_data.get("decision_no"):
        meta_parts.append(f"निर्णय नं.: {case_data['decision_no']}")
    if case_data.get("year_bs"):
        meta_parts.append(f"साल: {case_data['year_bs']}")
    if case_data.get("volume_bs"):
        meta_parts.append(f"भाग: {case_data['volume_bs']}")
    if case_data.get("issue_bs"):
        meta_parts.append(f"अङ्क: {case_data['issue_bs']}")
    if case_data.get("decision_date_bs"):
        meta_parts.append(f"फैसला मिति: {case_data['decision_date_bs']}")

    html_doc = f"""
    <html>
    <head>
      <style>
        @font-face {{
          font-family: 'NepaliFont';
          src: url('{reg_font}');
          font-weight: normal;
        }}
        @font-face {{
          font-family: 'NepaliFont';
          src: url('{bold_font}');
          font-weight: bold;
        }}
        body {{ font-family: 'NepaliFont', sans-serif; font-size: 10.5pt; line-height: 1.65; color: #1a1a1a; }}
        .kicker {{ font-size: 8.5pt; color: #7a5c2e; margin-bottom: 4px; }}
        h1 {{ font-size: 14.5pt; margin: 0 0 6px 0; color: #111; }}
        .meta-box {{ background-color: #f6f4ef; border: 1px solid #d8d4cc; padding: 8px 11px; margin-bottom: 14px; font-size: 9.5pt; }}
        p {{ margin: 0 0 8px 0; text-align: justify; }}
        .footer-note {{ margin-top: 14px; padding-top: 6px; border-top: 1px solid #e5e5e5; font-size: 8.5pt; color: #666; }}
      </style>
    </head>
    <body>
      <div class="kicker">नेपाल कानून पत्रिका (NKP) — मूल नेपाली फैसला</div>
      <h1>{_esc(case_data.get("raw_title_ne"))}</h1>
      <div class="meta-box">
        <div>{_esc(" | ".join(meta_parts) or case_data.get("raw_meta_ne", ""))}</div>
        <div>स्रोत: {_esc(case_data.get("source_url"))}</div>
      </div>
      {paras_html}
      <div class="footer-note">
        स्रोत: {_esc(case_data.get("source_url"))}
      </div>
    </body>
    </html>
    """

    out_path.parent.mkdir(parents=True, exist_ok=True)
    archive = fitz.Archive(str(font_dir))
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (42, 42, -42, -42)
    story = fitz.Story(html=html_doc, archive=archive)
    writer = fitz.DocumentWriter(str(out_path))
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()


def _update_index(entries: dict[str, dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries.values(), key=lambda x: int(x["nkp_page_id"]), reverse=True)
    INDEX_PATH.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_index() -> dict[str, dict[str, Any]]:
    if not INDEX_PATH.exists():
        return {}
    try:
        items = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        return {str(item["nkp_page_id"]): item for item in items}
    except Exception:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scrape Nepal Kanoon Patrika (nkp.gov.np) cases, translate to Legal English, and export PDFs."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--ids", type=int, nargs="+", help="Specific NKP full_detail IDs (e.g. --ids 10612 10613)")
    target.add_argument("--latest", type=int, help="Auto-discover and scrape the latest N decisions from nkp.gov.np")
    target.add_argument("--most-viewed", action="store_true", help="Scrape the 'Most Viewed Precedents' (धेरै हेरिएका नजिरहरु) from nkp.gov.np")
    target.add_argument("--start", type=int, help="Start of ID range (use together with --end)")
    parser.add_argument("--end", type=int, help="End of ID range (inclusive, used with --start)")
    parser.add_argument("--delay", type=float, default=1.5, help="Polite delay in seconds between HTTP requests (default: 1.5)")
    parser.add_argument("--translate", action="store_true", help="Translate scraped Nepali cases to Legal English via LLM API")
    parser.add_argument("--pdf", action="store_true", help="Generate formatted English PDFs (implies --translate)")
    parser.add_argument("--raw-pdf", action="store_true", help="Generate original Devanagari (Nepali) PDFs into output/raw_pdfs/")
    parser.add_argument("--overwrite", action="store_true", help="Re-scrape/re-translate even if output files already exist")

    args = parser.parse_args()
    do_translate = args.translate or args.pdf

    if args.start is not None:
        if args.end is None or args.end < args.start:
            parser.error("--start requires --end >= --start")
        page_ids = list(range(args.start, args.end + 1))
    elif args.latest is not None:
        print(f"[DISCOVER] Fetching latest {args.latest} case IDs from {BASE_URL}/ ...")
        page_ids = discover_latest_ids(args.latest)
        print(f"[DISCOVER] Found IDs: {page_ids}")
    elif args.most_viewed:
        print(f"[DISCOVER] Fetching 'Most Viewed Precedents' from {BASE_URL}/ ...")
        page_ids = discover_most_viewed_ids()
        print(f"[DISCOVER] Found Most Viewed IDs: {page_ids}")
    else:
        page_ids = list(dict.fromkeys(args.ids))

    RAW_JSON_DIR.mkdir(parents=True, exist_ok=True)
    if do_translate:
        EN_JSON_DIR.mkdir(parents=True, exist_ok=True)
    if args.pdf:
        PDF_DIR.mkdir(parents=True, exist_ok=True)
    if args.raw_pdf:
        RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)

    index_map = _load_index()
    ok_count = 0

    for idx, pid in enumerate(page_ids, start=1):
        raw_path = RAW_JSON_DIR / f"nkp_{pid}.json"
        en_path = EN_JSON_DIR / f"nkp_{pid}_en.json"

        print(f"\n[{idx}/{len(page_ids)}] NKP ID {pid}")
        if raw_path.exists() and not args.overwrite:
            case_data = json.loads(raw_path.read_text(encoding="utf-8"))
            print(f"  [CACHE] Loaded raw Nepali JSON: {case_data.get('raw_title_ne')}")
        else:
            try:
                case_data = scrape_nkp_case(pid)
            except Exception as exc:
                print(f"  [ERROR] Failed to fetch {pid}: {exc}")
                continue
            if not case_data:
                print(f"  [SKIP] No decision found at full_detail/{pid}")
                continue
            raw_path.write_text(json.dumps(case_data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"  [SCRAPED] Decision {case_data.get('decision_no') or '?'} "
                f"({case_data['paragraph_count']} paragraphs) -> {raw_path.name}"
            )
            if idx < len(page_ids) and args.delay > 0:
                time.sleep(args.delay)

        if is_editorial_notice_only(case_data):
            print(f"  [SKIP] Editorial review notice only (no full judgment) for NKP ID {pid}")
            continue

        entry: dict[str, Any] = {
            "nkp_page_id": pid,
            "decision_no": case_data.get("decision_no", ""),
            "year_bs": case_data.get("year_bs", ""),
            "decision_date_bs": case_data.get("decision_date_bs", ""),
            "raw_title_ne": case_data.get("raw_title_ne", ""),
            "source_url": case_data.get("source_url", ""),
            "raw_json": str(raw_path.relative_to(SCRIPT_DIR)),
        }

        if args.raw_pdf:
            dec_part = f"NKP_{case_data['decision_no']}" if case_data.get("decision_no") else f"NKP_id{pid}"
            raw_pdf_path = RAW_PDF_DIR / f"{dec_part}_ne_id{pid}.pdf"
            try:
                render_nepali_raw_pdf(case_data, raw_pdf_path)
                entry["raw_pdf_path"] = str(raw_pdf_path.relative_to(SCRIPT_DIR))
                print(f"  [RAW PDF] Saved -> {raw_pdf_path.name}")
            except Exception as exc:
                print(f"  [ERROR] Nepali PDF generation failed for {pid}: {exc}")

        en_case: dict[str, Any] | None = None
        if do_translate:
            if en_path.exists() and not args.overwrite:
                en_case = json.loads(en_path.read_text(encoding="utf-8"))
                if en_case.get("schema_version") != "lexi_case_v1":
                    en_case = _enrich_case_schema(en_case)
                    en_path.write_text(json.dumps(en_case, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  [CACHE] Loaded English translation: {en_case.get('case_title')}")
            else:
                try:
                    print("  [TRANSLATE] Translating to Legal English...")
                    en_case = translate_case_to_english(case_data)
                    en_path.write_text(json.dumps(en_case, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"  [TRANSLATED] {en_case.get('case_title')} -> {en_path.name}")
                except Exception as exc:
                    print(f"  [ERROR] Translation failed for {pid}: {exc}")
                    en_case = None

            if en_case:
                entry["case_title_en"] = en_case.get("case_title", "")
                entry["subject_en"] = en_case.get("subject", "")
                entry["english_json"] = str(en_path.relative_to(SCRIPT_DIR))

        if args.pdf and en_case:
            dec_part = f"NKP_{en_case['decision_no']}" if en_case.get("decision_no") else f"NKP_id{pid}"
            subj_part = _safe_slug(en_case.get("subject") or en_case.get("case_title") or "")
            pdf_path = PDF_DIR / f"{dec_part}_{subj_part}_id{pid}.pdf"
            try:
                render_english_pdf(en_case, pdf_path)
                entry["pdf_path"] = str(pdf_path.relative_to(SCRIPT_DIR))
                print(f"  [PDF] Saved -> {pdf_path.name}")
            except Exception as exc:
                print(f"  [ERROR] PDF generation failed for {pid}: {exc}")

        index_map[str(pid)] = entry
        _update_index(index_map)
        ok_count += 1

    print(f"\nDone! Processed {ok_count}/{len(page_ids)} cases. Catalog: {INDEX_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
