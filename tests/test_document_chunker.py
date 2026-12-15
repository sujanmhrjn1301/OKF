from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from document_uploader import (
    DocumentProfile,
    clean_statutory_text,
    parse_statutory_pages,
)


def _profile(doc_category: str = "act", doc_id: str = "sample_act", title: str = "Sample Act, 2080") -> DocumentProfile:
    return DocumentProfile(
        doc_id=doc_id,
        title=title,
        short_title=title,
        doc_category=doc_category,
    )


def test_lettered_sections_and_control_char_markers_parsed_cleanly() -> None:
    pages = [
        (
            1,
            clean_statutory_text(
                "Sample Aviation Act, 2015\n"
                "Amendments:\n"
                "1. Sample (First Amendment) Act, 2030\n"
                "Preamble:\n"
                "Whereas it is expedient to regulate aviation.\n"
                "1. Short title and commencement: (1) This Act may be called the Sample Aviation Act.\n"
                "\x043.\n"
                "Power to Frame Rules: (1) Government may frame rules.\n"
                "9. Punishment: Any person violating rules shall be fined.\n"
                "9A. Offence and Punishment: (1) Unauthorized entry is an offence.\n"
                "9B. Aircraft in flight: Meaning of aircraft in flight.\n"
                "\x0410. Penalties for dangerous flying: (1) Imprisonment up to 5 years.\n"
                "10A. Special jurisdiction: Special courts may try offences.\n"
                "\x0512. The Authority to hear cases, and proceedings: (1) District Court has jurisdiction.\n"
                "12A.\n"
                "..........\n"
                "13. Customs: Customs law applies.\n",
                page_num=1,
            ),
        )
    ]

    chunks = parse_statutory_pages(pages, _profile())
    refs = [c.structural_ref for c in chunks]
    assert refs == [
        "Preamble",
        "Section 1",
        "Section 3",
        "Section 9",
        "Section 9A",
        "Section 9B",
        "Section 10",
        "Section 10A",
        "Section 12",
        "Section 13",
    ]
    sec_9a = next(c for c in chunks if c.structural_ref == "Section 9A")
    assert sec_9a.unit_number == 9
    assert sec_9a.unit_label == "9A"
    sec_10 = next(c for c in chunks if c.structural_ref == "Section 10")
    assert sec_10.unit_number == 10
    assert sec_10.unit_label == "10"
    assert "Imprisonment up to 5 years" in sec_10.content
    assert "Imprisonment up to 5 years" not in next(c for c in chunks if c.structural_ref == "Section 9").content


def test_prose_chapter_references_rejected_as_headings() -> None:
    pages = [
        (
            1,
            "Preamble:\n"
            "Chapter-1\n"
            "Preliminary\n"
            "1. Short title: This Code applies to criminal procedure.\n"
            "Chapter-20, Sections 256 and 257 shall apply to appeals filed under this Code.\n"
            "2. Definitions: Unless the subject otherwise requires.\n"
            "Chapter-2 Offences and Investigation\n"
            "3. Investigation: Police shall investigate promptly.\n",
        )
    ]
    chunks = parse_statutory_pages(pages, _profile(doc_category="code"))
    sec_1 = next(c for c in chunks if c.structural_ref == "Section 1")
    sec_2 = next(c for c in chunks if c.structural_ref == "Section 2")
    sec_3 = next(c for c in chunks if c.structural_ref == "Section 3")

    assert sec_1.parent_title == "Preliminary"
    assert sec_2.parent_title == "Preliminary"
    assert "Chapter-20, Sections 256" in sec_1.content
    assert sec_3.parent_number == 2
    assert sec_3.parent_title == "Offences and Investigation"


def test_constitution_articles_and_schedules_never_create_fake_sections() -> None:
    pages = [
        (
            1,
            "The Constitution of Nepal\n"
            "Amendments:\n"
            "1. The Constitution of Nepal (First Amendment), 2016\n"
            "Preamble:\n"
            "We, the sovereign people of Nepal.\n"
            "Part-1 Preliminary\n"
            "1. Constitution as fundamental law: (1) This Constitution is the fundamental law.\n"
            "2. Sovereignty: Sovereignty vests in the Nepali people.\n"
            "Schedule-1\n"
            "(Relating to clause (2) of Article 8)\n"
            "1. Taplejung\n"
            "2. Panchthar\n"
            "3. Ilam\n"
            "\uf0a3Schedule-2\n"
            "(Relating to clause (1) of Article 9)\n"
            "1. National Anthem line one.\n"
            "2. National Anthem line two.\n",
        )
    ]
    chunks = parse_statutory_pages(pages, _profile(doc_category="constitution", doc_id="constitution", title="Constitution of Nepal, 2015"))
    refs = [c.structural_ref for c in chunks]
    assert refs == ["Preamble", "Article 1", "Article 2", "Schedule 1", "Schedule 2"]
    assert all(c.doc_type != "section" for c in chunks)
    sch1 = next(c for c in chunks if c.structural_ref == "Schedule 1")
    assert "Taplejung" in sch1.content and "Ilam" in sch1.content


def test_chapter_restarted_rule_numbering_uses_scope_label() -> None:
    pages = [
        (
            1,
            "Preamble:\n"
            "Chapter-1 Preliminary\n"
            "1. Short title: These Rules apply to aviation security.\n"
            "2. Definitions: In these Rules.\n"
            "Chapter-2 Screening\n"
            "1. Screening of passengers: Every passenger shall be screened.\n"
            "2. Baggage check: All baggage shall be checked.\n",
        )
    ]
    chunks = parse_statutory_pages(pages, _profile(doc_category="act", doc_id="sample_rules", title="Sample Rules"))
    sec_chunks = [c for c in chunks if c.doc_type == "section"]
    assert len(sec_chunks) == 4
    keys = [(c.scope_label, c.unit_label) for c in sec_chunks]
    assert len(keys) == len(set(keys))
    assert ("Chapter 2", "1") in keys
    assert ("Chapter 2", "2") in keys


def test_long_provision_splits_at_subclause_boundaries_preserving_header() -> None:
    subclauses = "\n".join(
        f"({i}) Sub-clause {i} defines detailed aviation safety obligations and compliance procedures "
        f"for licensed operators, aerodrome managers, and crew members under this Act. " * 6
        for i in range(1, 9)
    )
    pages = [
        (
            1,
            "Preamble:\n"
            "1. Short title: Short title.\n"
            f"9A. Offence and Punishment:\n{subclauses}\n"
            "10. Penalties: Short section 10.\n",
        )
    ]
    chunks = parse_statutory_pages(pages, _profile())
    sec_9a_parts = [c for c in chunks if c.unit_label == "9A"]
    sec_10_parts = [c for c in chunks if c.unit_label == "10"]

    assert len(sec_9a_parts) >= 2
    assert len(sec_10_parts) == 1
    assert [c.part_index for c in sec_9a_parts] == list(range(1, len(sec_9a_parts) + 1))
    assert all(c.part_total == len(sec_9a_parts) for c in sec_9a_parts)
    assert all(c.content.startswith("## Section 9A: Offence and Punishment\n\n") for c in sec_9a_parts)
    assert all(len(c.content) <= 5500 for c in sec_9a_parts)
    # Never merged across provisions
    assert "Short section 10." not in " ".join(c.content for c in sec_9a_parts)


def test_dry_run_quality_gate_passes_on_penal_code_and_constitution() -> None:
    from document_uploader import dry_run_parse

    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw_pdf"
    penal = dry_run_parse(raw_dir / "national_penal_code.pdf")
    assert penal["passed"], penal["failures"]
    assert penal["coverage_pct"] >= 97.0
    assert penal["max_chunk_chars"] <= 6000
    assert not penal["duplicate_keys"]
    assert not penal["prose_parent_titles"]

    con = dry_run_parse(raw_dir / "const.pdf")
    assert con["passed"], con["failures"]
    assert con["coverage_pct"] >= 97.0
    assert con["max_chunk_chars"] <= 6000
    assert not con["duplicate_keys"]
    assert not con["prose_parent_titles"]


def test_extract_legal_citation_edges_deduplicates_split_chunks() -> None:
    from document_uploader import DocumentProfile, ParsedChunk, extract_legal_citation_edges

    profile = DocumentProfile(
        doc_id="sample_act",
        title="Sample Act",
        short_title="Sample Act",
        doc_category="act",
        year_bs="2080",
        year_ad="2023",
        act_number=None,
        jurisdiction="Federal",
        language="English",
        tags=[],
        total_pages=5,
        detected_markers=[],
    )
    chunks = [
        ParsedChunk(
            chunk_index=0,
            doc_type="section",
            structural_ref="Section 5",
            unit_number=5,
            unit_label="5",
            scope_label="",
            part_index=1,
            part_total=2,
            parent_number=1,
            parent_title="General",
            title="Section 5: Rule",
            content="As provided in Section 2 and sub-section (1) of Section 2.",
            page=1,
            clause_count=1,
            sub_clause_count=1,
            proviso_count=0,
            metadata={},
        ),
        ParsedChunk(
            chunk_index=1,
            doc_type="section",
            structural_ref="Section 5",
            unit_number=5,
            unit_label="5",
            scope_label="",
            part_index=2,
            part_total=2,
            parent_number=1,
            parent_title="General",
            title="Section 5: Rule",
            content="Subject to Section 2 and sub-section (2) of Section 2.",
            page=2,
            clause_count=1,
            sub_clause_count=1,
            proviso_count=0,
            metadata={},
        ),
        ParsedChunk(
            chunk_index=2,
            doc_type="section",
            structural_ref="Section 2",
            unit_number=2,
            unit_label="2",
            scope_label="",
            part_index=1,
            part_total=1,
            parent_number=1,
            parent_title="General",
            title="Section 2: Definitions",
            content="In this Act...",
            page=1,
            clause_count=1,
            sub_clause_count=0,
            proviso_count=0,
            metadata={},
        ),
    ]
    edges = extract_legal_citation_edges(chunks, profile)
    assert len(edges) == 1
    assert edges[0]["source_unit_number"] == 5
    assert edges[0]["target_document_id"] == "sample_act"
    assert edges[0]["target_unit_number"] == 2
    assert edges[0]["metadata"]["pinpoint"] == ["2(1)", "2(2)"]
