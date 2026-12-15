"""Unit tests for case-chunking/chunk_cases.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CASE_CHUNKING_DIR = ROOT_DIR / "case-chunking"
if str(CASE_CHUNKING_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_CHUNKING_DIR))

from chunk_cases import (
    DEFAULT_INPUT_DIR,
    HARD_MAX_CHUNK_CHARS,
    chunk_all_cases,
    extract_case_statute_edges,
    parse_case_json,
)


def test_parse_single_nkp_case_produces_three_semantic_sections() -> None:
    sample = DEFAULT_INPUT_DIR / "nkp_10137_en.json"
    profile, chunks = parse_case_json(sample)

    assert profile.doc_id == "nkp_11041"
    assert profile.decision_no == "11041"
    assert profile.year_bs == 2080
    doc_types = {c.doc_type for c in chunks}
    assert {"ratio_decidendi", "facts_and_issues", "reasoning_and_holding"} <= doc_types
    assert all(len(c.content) <= HARD_MAX_CHUNK_CHARS for c in chunks)
    assert all(c.content.startswith("Case: ") for c in chunks)

    edges = extract_case_statute_edges(profile)
    const_targets = {e["target_unit_number"] for e in edges if e["target_document_id"] == "constitution"}
    assert {44, 46, 133} <= const_targets


def test_all_nkp_cases_pass_chunking_quality_gate() -> None:
    summary = chunk_all_cases(input_dir=DEFAULT_INPUT_DIR, write_output=False)
    assert summary["total_cases"] >= 80
    assert summary["total_chunks"] >= summary["total_cases"] * 3
    assert summary["max_chunk_chars"] <= HARD_MAX_CHUNK_CHARS
    assert summary["total_statute_edges"] > 0
