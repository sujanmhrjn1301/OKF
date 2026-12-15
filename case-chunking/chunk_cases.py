"""
chunk_cases.py -- Standalone Supreme Court (NKP) Case Law Chunker & Validator

Reads translated Nepal Kanoon Patrika (NKP) case JSONs from:
    case-scrape/output/english_json/nkp_*_en.json

Produces retrieval-optimized, bounded, self-contained chunks per case:
  1. ratio_decidendi       (Binding legal principles / Siddhanta)
  2. facts_and_issues      (Material facts + legal issues framed by the Court)
  3. reasoning_and_holding (Court's reasoning, holding, and directive orders;
                            automatically split at paragraph/sentence boundaries
                            when oversized while preserving the case header)

Also extracts case-to-statute citation edges (e.g., NKP case -> Constitution Article 20,
National Penal Code Section 177, Criminal Procedure Code Section 14) for knowledge.citation_edges.

Usage (local only, NO database writes):
    python case-chunking/chunk_cases.py
    python case-chunking/chunk_cases.py --dry-run
    python case-chunking/chunk_cases.py --input-dir case-scrape/output/english_json --output-dir case-chunking/output
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = BASE_DIR / "case-scrape" / "output" / "english_json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"

MAX_CASE_CHUNK_CHARS = 3600
HARD_MAX_CHUNK_CHARS = 4800

# Mapping from normalized statute keywords in `statutes_cited` -> (knowledge.documents.id, unit_kind)
OLD_CONSTITUTION_RE = re.compile(
    r"interim\s+constitution|kingdom\s+of\s+nepal|अन्तरिम\s+संविधान|अधिराज्यको\s+संविधान|\b2047\b|\b2063\b|\b2019\b",
    re.IGNORECASE,
)

STATUTE_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"constitution\s+of\s+nepal|नेपालको\s+संविधान", re.IGNORECASE), "constitution", "article"),
    (
        re.compile(
            r"(?:national|muluki)\s+(?:penal|criminal)\s*\(?code\)?(?:\s*act)?|muluki\s+aparadh|मुलुकी\s+अपराध\s+संहिता",
            re.IGNORECASE,
        ),
        "national_penal_code",
        "section",
    ),
    (
        re.compile(
            r"(?:national|muluki)\s+criminal\s+procedure\s*\(?code\)?(?:\s*act)?|muluki\s+faujdari\s+karyavidhi|मुलुकी\s+फौजदारी\s+कार्यविधि",
            re.IGNORECASE,
        ),
        "criminal_procedure",
        "section",
    ),
    (re.compile(r"electronic\s+transactions?\s+act|विद्युतीय.*कारोबार\s+ऐन", re.IGNORECASE), "electronic_transaction_act", "section"),
    (re.compile(r"electronic\s+commerce\s+act|e-?commerce\s+act", re.IGNORECASE), "e_commerce_act", "section"),
    (re.compile(r"privacy\s+act|वैयक्तिक\s+गोपनीयता", re.IGNORECASE), "privacy_act", "section"),
    (re.compile(r"right\s+to\s+information\s+act|सूचनाको\s+हक", re.IGNORECASE), "right_to_information", "section"),
    (re.compile(r"narcotic\s+drugs?\s*\(?control\)?\s*act|लागू\s*औषध", re.IGNORECASE), "narcotic_drugs_control_act_2033", "section"),
    (re.compile(r"banking\s+offences?\s+and\s+punishment\s+act|बैंकिङ\s+कसुर", re.IGNORECASE), "banking_offence_and_punishment_act", "section"),
]


@dataclass
class CaseDocumentProfile:
    doc_id: str
    decision_no: str
    decision_num_int: int
    citation_label: str
    case_title: str
    short_title: str
    subject: str
    court_and_bench: str
    judges: list[str]
    case_number: str
    decision_date_bs: str
    year_bs: int | None
    volume_bs: str
    issue_bs: str
    nkp_page_id: int | None
    source_url: str
    domain_id: str
    procedural_posture: str
    victim_privacy_redacted: bool
    statutes_cited: list[str]
    tags: list[str]
    source_file: str


@dataclass
class CaseChunk:
    chunk_index: int
    document_id: str
    file_path: str
    doc_type: str  # ratio_decidendi | facts_and_issues | reasoning_and_holding
    structural_ref: str
    unit_number: int
    parent_number: int | None
    parent_title: str
    title: str
    description: str
    content: str
    part_index: int = 1
    part_total: int = 1
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class CaseChunkValidationError(ValueError):
    """Raised when a parsed case fails structural or length quality checks."""


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    m = re.search(r"\d+", str(value))
    return int(m.group()) if m else None


def _clean_text(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(text))
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _strip_devanagari_parens(text: str) -> str:
    """Remove trailing Devanagari parentheticals like '(मुलुकी अपराध संहिता, २०७४)' to keep chunk headers compact."""
    cleaned = re.sub(r"\s*\([^)]*[\u0900-\u097F][^)]*\)", "", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _format_case_header(profile: CaseDocumentProfile) -> str:
    """Build a compact (~300-400 char), retrieval-rich header prepended to every chunk of a case."""
    title_short = profile.case_title[:160] + ("..." if len(profile.case_title) > 160 else "")
    lines = [
        f"Case: {title_short}",
        f"Citation: {profile.citation_label}" + (f" | {profile.court_and_bench}" if profile.court_and_bench else ""),
    ]
    if profile.decision_date_bs:
        lines.append(f"Decision Date (BS): {profile.decision_date_bs}")
    if profile.subject:
        subj_short = profile.subject[:200] + ("..." if len(profile.subject) > 200 else "")
        lines.append(f"Subject: {subj_short}")
    if profile.statutes_cited:
        compact_statutes = [_strip_devanagari_parens(s) for s in profile.statutes_cited[:5]]
        compact_statutes = [s for s in compact_statutes if s]
        joined = "; ".join(compact_statutes)
        if len(joined) > 220:
            joined = joined[:217].rsplit(";", 1)[0].strip() + "..."
        if joined:
            lines.append(f"Statutes Cited: {joined}")
    return "\n".join(lines)


def _split_body_at_boundaries(body: str, max_body_chars: int) -> list[str]:
    """Split a long case section at paragraph, newline, or sentence boundaries."""
    body = _clean_text(body)
    if not body or len(body) <= max_body_chars:
        return [body] if body else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            parts.append("\n\n".join(current).strip())
            current = []
            current_len = 0

    for para in paragraphs:
        if len(para) <= max_body_chars:
            added_len = len(para) + (2 if current else 0)
            if current and current_len + added_len > max_body_chars:
                flush()
            current.append(para)
            current_len += len(para) + (2 if len(current) > 1 else 0)
            continue

        # Oversized single paragraph: split by sentence boundaries
        flush()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", para) if s.strip()]
        sent_buf: list[str] = []
        sent_len = 0
        for sent in sentences:
            if len(sent) > max_body_chars:
                if sent_buf:
                    parts.append(" ".join(sent_buf).strip())
                    sent_buf = []
                    sent_len = 0
                # Hard word-boundary fallback for giant run-on sentences
                words = sent.split()
                wbuf: list[str] = []
                wlen = 0
                for w in words:
                    if wbuf and wlen + len(w) + 1 > max_body_chars:
                        parts.append(" ".join(wbuf))
                        wbuf = [w]
                        wlen = len(w)
                    else:
                        wbuf.append(w)
                        wlen += len(w) + (1 if len(wbuf) > 1 else 0)
                if wbuf:
                    parts.append(" ".join(wbuf))
                continue

            if sent_buf and sent_len + len(sent) + 1 > max_body_chars:
                parts.append(" ".join(sent_buf).strip())
                sent_buf = [sent]
                sent_len = len(sent)
            else:
                sent_buf.append(sent)
                sent_len += len(sent) + (1 if len(sent_buf) > 1 else 0)
        if sent_buf:
            parts.append(" ".join(sent_buf).strip())

    flush()
    return [p for p in parts if p]


def _match_statute(entry: str) -> tuple[str, str] | None:
    """Match a single `statutes_cited` string to (document_id, unit_kind), avoiding old-constitution collisions."""
    # Check specific procedural code BEFORE penal code so "Criminal Procedure Code" never hits "Criminal Code"
    for pattern, doc_id, kind in (
        STATUTE_PATTERNS[2],  # criminal_procedure
        STATUTE_PATTERNS[1],  # national_penal_code
        STATUTE_PATTERNS[3],  # electronic_transaction_act
        STATUTE_PATTERNS[4],  # e_commerce_act
        STATUTE_PATTERNS[5],  # privacy_act
        STATUTE_PATTERNS[6],  # right_to_information
        STATUTE_PATTERNS[7],  # narcotic_drugs_control_act_2033
        STATUTE_PATTERNS[8],  # banking_offence_and_punishment_act
    ):
        if pattern.search(entry):
            return doc_id, kind

    # Match 2015 / 2072 Constitution of Nepal only (exclude Interim 2063 / Kingdom 2047 / 2019)
    const_pat, const_id, const_kind = STATUTE_PATTERNS[0]
    if const_pat.search(entry) and not OLD_CONSTITUTION_RE.search(entry):
        return const_id, const_kind

    return None


def _extract_statute_tags(statutes_cited: list[str]) -> list[str]:
    tags: list[str] = []
    for entry in statutes_cited:
        matched = _match_statute(entry)
        if matched and matched[0] not in tags:
            tags.append(matched[0])
    return tags


def extract_case_statute_edges(
    profile: CaseDocumentProfile,
    known_doc_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Extract citation edges linking this Supreme Court case (source) to specific
    statutory Articles/Sections (target) listed in `statutes_cited`.
    """
    edges: dict[tuple[str, int], dict[str, Any]] = {}

    for entry in profile.statutes_cited:
        matched = _match_statute(entry)
        if not matched:
            continue
        matched_doc, unit_kind = matched
        if known_doc_ids is not None and matched_doc not in known_doc_ids:
            continue

        # Extract numbers following Articles / Sections / Sec. / Art.
        num_spans = re.findall(
            r"(?:Articles?|Arts?\.|Sections?|Secs?\.|Rules?)\s*([0-9,\s\-and()]+)",
            entry,
            re.IGNORECASE,
        )
        unit_numbers: set[int] = set()
        for span in num_spans:
            # Strip parenthetical clause numbers like 133(2)-(3) -> keep 133
            cleaned_span = re.sub(r"\([^)]*\)", "", span)
            for m in re.finditer(r"\b(\d{1,3})\b", cleaned_span):
                val = int(m.group(1))
                if 1 <= val <= 500:
                    unit_numbers.add(val)

        for u_num in sorted(unit_numbers):
            key = (matched_doc, u_num)
            if key in edges:
                continue
            unit_label = "Article" if unit_kind == "article" else "Section"
            edges[key] = {
                "source_document_id": profile.doc_id,
                "source_unit_number": profile.decision_num_int,
                "target_document_id": matched_doc,
                "target_unit_number": u_num,
                "relation_type": "interprets_provision",
                "metadata": {
                    "scope": "PRECEDENT_TO_STATUTE",
                    "case_citation": profile.citation_label,
                    "case_title": profile.case_title,
                    "decision_no": profile.decision_no,
                    "source_url": profile.source_url,
                    "relationship_label": f"{profile.citation_label} -> {unit_label} {u_num} ({matched_doc})",
                    "raw_citation": entry,
                },
            }

    return list(edges.values())


def parse_case_json(
    json_path: str | Path,
    max_chunk_chars: int = MAX_CASE_CHUNK_CHARS,
) -> tuple[CaseDocumentProfile, list[CaseChunk]]:
    """Parse one NKP English JSON file into a CaseDocumentProfile and bounded CaseChunks."""
    path = Path(json_path)
    data = json.loads(path.read_text(encoding="utf-8"))

    decision_no = str(data.get("decision_no") or "").strip()
    decision_num_int = _safe_int(decision_no) or _safe_int(data.get("nkp_page_id")) or 0
    if not decision_no:
        decision_no = str(decision_num_int or path.stem)

    doc_id = f"nkp_{decision_no}"
    citation_label = _clean_text(data.get("citation_label") or f"NKP Decision No. {decision_no}")
    case_title = _clean_text(data.get("case_title") or data.get("raw_title_ne") or citation_label)
    subject = _clean_text(data.get("subject") or "")
    court_and_bench = _clean_text(data.get("court_and_bench") or "Supreme Court of Nepal")
    judges = [_clean_text(j) for j in (data.get("judges") or []) if _clean_text(j)]
    case_number = _clean_text(data.get("case_number") or "")
    decision_date_bs = _clean_text(data.get("decision_date_bs") or "")
    year_bs = _safe_int(data.get("year_bs") or data.get("nkp_publication_year_bs"))
    volume_bs = str(data.get("volume_bs") or "").strip()
    issue_bs = str(data.get("issue_bs") or "").strip()
    nkp_page_id = _safe_int(data.get("nkp_page_id"))
    source_url = _clean_text(data.get("source_url") or "")
    domain_id = _clean_text(data.get("domain_id") or data.get("category") or "general_law")
    stage1 = data.get("stage1_brief") if isinstance(data.get("stage1_brief"), dict) else {}
    procedural_posture = _clean_text(
        data.get("procedural_posture") or stage1.get("procedural_posture") or "final_judgment"
    )
    victim_privacy_redacted = bool(data.get("victim_privacy_redacted", False))
    statutes_cited = [_clean_text(s) for s in (data.get("statutes_cited") or []) if _clean_text(s)]

    statute_tags = _extract_statute_tags(statutes_cited)
    base_tags = list(dict.fromkeys(["precedent", "supreme_court", "nkp", domain_id, *statute_tags]))

    profile = CaseDocumentProfile(
        doc_id=doc_id,
        decision_no=decision_no,
        decision_num_int=decision_num_int,
        citation_label=citation_label,
        case_title=case_title,
        short_title=citation_label,
        subject=subject,
        court_and_bench=court_and_bench,
        judges=judges,
        case_number=case_number,
        decision_date_bs=decision_date_bs,
        year_bs=year_bs,
        volume_bs=volume_bs,
        issue_bs=issue_bs,
        nkp_page_id=nkp_page_id,
        source_url=source_url,
        domain_id=domain_id,
        procedural_posture=procedural_posture,
        victim_privacy_redacted=victim_privacy_redacted,
        statutes_cited=statutes_cited,
        tags=base_tags,
        source_file=path.name,
    )

    header = _format_case_header(profile)
    # Reserve space for header + section heading; keep at least 1200 chars for body
    max_body_chars = max(1200, max_chunk_chars - len(header) - 80)

    # Assemble the 3 semantic sections directly from structured fields
    ratio_items = [_clean_text(r) for r in (data.get("ratio_decidendi") or []) if _clean_text(r)]
    facts_text = _clean_text(data.get("facts_summary") or "")
    issues_items = [_clean_text(i) for i in (data.get("issues") or []) if _clean_text(i)]
    reasoning_text = _clean_text(data.get("court_reasoning_and_holding") or "")
    directive_items = [
        _clean_text(d)
        for d in (data.get("directive_orders") or data.get("directives") or [])
        if _clean_text(d)
    ]

    sections: list[tuple[str, str, str]] = []

    if ratio_items:
        ratio_body = "Legal Principles (Ratio Decidendi / Siddhanta):\n" + "\n".join(
            f"- {item}" for item in ratio_items
        )
        sections.append(("ratio_decidendi", "Ratio Decidendi", ratio_body))

    facts_parts: list[str] = []
    if facts_text:
        facts_parts.append(f"Material Facts:\n{facts_text}")
    if issues_items:
        facts_parts.append("Legal Issues:\n" + "\n".join(f"- {item}" for item in issues_items))
    if facts_parts:
        sections.append(("facts_and_issues", "Facts & Issues", "\n\n".join(facts_parts)))

    reasoning_parts: list[str] = []
    if reasoning_text:
        reasoning_parts.append(f"Court's Reasoning & Final Holding:\n{reasoning_text}")
    if directive_items and "directive order" not in reasoning_text.lower():
        reasoning_parts.append(
            "Directive Orders:\n" + "\n".join(f"{idx}. {item}" for idx, item in enumerate(directive_items, 1))
        )
    if reasoning_parts:
        sections.append(("reasoning_and_holding", "Reasoning & Holding", "\n\n".join(reasoning_parts)))

    chunks: list[CaseChunk] = []
    chunk_idx = 0
    rel_file_path = f"case-scrape/output/english_json/{path.name}"

    for sec_type, sec_label, sec_body in sections:
        body_slices = _split_body_at_boundaries(sec_body, max_body_chars)
        total_parts = len(body_slices)
        for p_idx, body_slice in enumerate(body_slices, start=1):
            part_suffix = f" (Part {p_idx}/{total_parts})" if total_parts > 1 else ""
            structural_ref = f"{citation_label} — {sec_label}{part_suffix}"
            content = f"{header}\n\n{body_slice}"

            chunk_meta = {
                "decision_no": decision_no,
                "citation_label": citation_label,
                "case_title": case_title,
                "case_number": case_number,
                "court_and_bench": court_and_bench,
                "judges": judges,
                "decision_date_bs": decision_date_bs,
                "source_url": source_url,
                "domain_id": domain_id,
                "procedural_posture": procedural_posture,
                "statutes_cited": statutes_cited,
                "section_type": sec_type,
                "part_index": p_idx,
                "part_total": total_parts,
            }

            chunks.append(
                CaseChunk(
                    chunk_index=chunk_idx,
                    document_id=doc_id,
                    file_path=rel_file_path,
                    doc_type=sec_type,
                    structural_ref=structural_ref,
                    unit_number=decision_num_int,
                    parent_number=year_bs,
                    parent_title=subject[:200] if subject else case_title[:200],
                    title=f"{citation_label}: {case_title}",
                    description=subject,
                    content=content,
                    part_index=p_idx,
                    part_total=total_parts,
                    tags=list(dict.fromkeys([*base_tags, sec_type])),
                    metadata=chunk_meta,
                )
            )
            chunk_idx += 1

    validate_case_chunks(profile, chunks)
    return profile, chunks


def validate_case_chunks(profile: CaseDocumentProfile, chunks: list[CaseChunk]) -> None:
    """Quality gate ensuring every chunked case is clean, non-empty, unique, and bounded."""
    if not chunks:
        raise CaseChunkValidationError(f"{profile.source_file}: yielded 0 chunks.")

    seen_refs: set[str] = set()
    for c in chunks:
        if not c.content.strip():
            raise CaseChunkValidationError(f"{profile.source_file}: empty chunk at index {c.chunk_index}.")
        if len(c.content) > HARD_MAX_CHUNK_CHARS:
            raise CaseChunkValidationError(
                f"{profile.source_file}: chunk '{c.structural_ref}' exceeded hard limit "
                f"({len(c.content)} > {HARD_MAX_CHUNK_CHARS} chars)."
            )
        if c.structural_ref in seen_refs:
            raise CaseChunkValidationError(
                f"{profile.source_file}: duplicate structural_ref '{c.structural_ref}'."
            )
        seen_refs.add(c.structural_ref)


def chunk_all_cases(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path | None = DEFAULT_OUTPUT_DIR,
    max_chunk_chars: int = MAX_CASE_CHUNK_CHARS,
    write_output: bool = True,
) -> dict[str, Any]:
    """Chunk all NKP English case JSONs in `input_dir` and optionally write JSONL + summary report."""
    json_files = sorted(input_dir.glob("nkp_*_en.json"))
    if not json_files:
        raise FileNotFoundError(f"No nkp_*_en.json files found in {input_dir}")

    all_records: list[dict[str, Any]] = []
    section_counts: dict[str, int] = {}
    domain_counts: dict[str, int] = {}
    chunk_lengths: list[int] = []
    split_cases = 0
    total_edges = 0
    edges_by_statute: dict[str, int] = {}

    for path in json_files:
        profile, chunks = parse_case_json(path, max_chunk_chars=max_chunk_chars)
        edges = extract_case_statute_edges(profile)

        domain_counts[profile.domain_id] = domain_counts.get(profile.domain_id, 0) + 1
        if any(c.part_total > 1 for c in chunks):
            split_cases += 1

        for c in chunks:
            section_counts[c.doc_type] = section_counts.get(c.doc_type, 0) + 1
            chunk_lengths.append(len(c.content))

        for e in edges:
            total_edges += 1
            tgt = e["target_document_id"]
            edges_by_statute[tgt] = edges_by_statute.get(tgt, 0) + 1

        all_records.append(
            {
                "profile": asdict(profile),
                "chunks": [asdict(c) for c in chunks],
                "citation_edges": edges,
            }
        )

    summary = {
        "total_cases": len(all_records),
        "total_chunks": len(chunk_lengths),
        "cases_with_split_sections": split_cases,
        "min_chunk_chars": min(chunk_lengths) if chunk_lengths else 0,
        "avg_chunk_chars": round(sum(chunk_lengths) / len(chunk_lengths)) if chunk_lengths else 0,
        "max_chunk_chars": max(chunk_lengths) if chunk_lengths else 0,
        "section_counts": section_counts,
        "domain_counts": dict(sorted(domain_counts.items(), key=lambda x: -x[1])),
        "total_statute_edges": total_edges,
        "edges_by_statute": dict(sorted(edges_by_statute.items(), key=lambda x: -x[1])),
    }

    if write_output and output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = output_dir / "chunked_cases.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in all_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        report_path = output_dir / "chunk_report.json"
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["jsonl_path"] = str(jsonl_path)
        summary["report_path"] = str(report_path)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk NKP Supreme Court JSON cases (local only, no DB writes).")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Directory containing nkp_*_en.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for JSONL & report")
    parser.add_argument("--max-chars", type=int, default=MAX_CASE_CHUNK_CHARS, help="Target max chars per chunk")
    parser.add_argument("--dry-run", action="store_true", help="Validate & print summary without writing output files")
    args = parser.parse_args()

    summary = chunk_all_cases(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_chunk_chars=args.max_chars,
        write_output=not args.dry_run,
    )

    print("=" * 72)
    print("  NKP CASE LAW CHUNKING SUMMARY (LOCAL VALIDATION PASSED)")
    print("=" * 72)
    print(f"Total Cases Processed     : {summary['total_cases']}")
    print(f"Total Chunks Generated    : {summary['total_chunks']}")
    print(f"Cases With Split Sections : {summary['cases_with_split_sections']}")
    print(
        f"Chunk Size (chars)        : min={summary['min_chunk_chars']} | "
        f"avg={summary['avg_chunk_chars']} | max={summary['max_chunk_chars']}"
    )
    print(f"Section Breakdown         : {summary['section_counts']}")
    print(f"Domain Breakdown          : {summary['domain_counts']}")
    print(f"Case->Statute Edges Found : {summary['total_statute_edges']} {summary['edges_by_statute']}")
    if summary.get("jsonl_path"):
        print(f"Output JSONL              : {summary['jsonl_path']}")
        print(f"Output Report             : {summary['report_path']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
