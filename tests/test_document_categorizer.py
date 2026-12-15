"""
test_document_categorizer.py -- Unit & API tests for the reusable legal document categorizer.
"""

from __future__ import annotations

from typing import Any

import pytest

from document_categorizer import (
    categorize_document,
    detect_document_instrument_type,
    enrich_document_with_category,
    filter_documents,
    list_categories,
    normalize_category_id,
    normalize_doc_type,
)


@pytest.mark.parametrize(
    ("title", "filename", "expected_cat", "expected_type"),
    [
        ("Constitution of Nepal, 2015", "const.pdf", "constitutional_and_governance", "constitution"),
        ("The National Penal (Code) Act, 2017", "national_penal_code.pdf", "criminal_and_justice", "code"),
        ("The National Criminal Procedure (Code) Act, 2017", "national_criminal_procedure.pdf", "criminal_and_justice", "code"),
        ("Narcotic Drugs (Control) Act, 2033 (1976)", "narcotic_drugs_control_act_2033.pdf", "criminal_and_justice", "act"),
        ("Electronic Commerce Act, 2081 (2025)", "e-commerce_act.pdf", "cyber_and_digital", "act"),
        ("The Electronic Transactions Act, 2063 (2008)", "electronic_transaction_act.pdf", "cyber_and_digital", "act"),
        ("Banking Offence and Punishment Act, 2064 (2008)", "banking_offence_and_punishment_act.pdf", "banking_and_finance", "act"),
        ("Prevention of Asset Laundering Act, 2064", "an_act_promulgated_for_the_prevention_of_asset_laundering_2064.pdf", "banking_and_finance", "act"),
        ("Securities Act, 2007", "securities_act_2007.pdf", "banking_and_finance", "act"),
        ("Securities Businessperson (Merchant Banker) Regulations, 2008", "securities_businessperson_merchant_banker_regulations_2008.pdf", "banking_and_finance", "regulation"),
        ("Civil Aviation Act, 2015", "civil_aviation_act_2015.pdf", "aviation_and_transport", "act"),
        ("Civil Aviation Security Rules, 2016", "civil_aviation_security_rules_2016.pdf", "aviation_and_transport", "rule"),
        ("NBC 206 Architectural Design Requirements, 2003", "a_nbc_code_206_architectural_design_requirements_2003.pdf", "building_and_infrastructure", "code"),
        ("The Privacy Act, 2075 (2018)", "privacy_act.pdf", "constitutional_and_governance", "act"),
        ("Right to Information Act, 2064 (2007)", "right_to_information.pdf", "constitutional_and_governance", "act"),
        ("Companies Act, 2063 (2006)", "companies_act.pdf", "civil_and_commercial", "act"),
    ],
)
def test_categorize_document_classifies_nepali_statutes(
    title: str,
    filename: str,
    expected_cat: str,
    expected_type: str,
) -> None:
    res = categorize_document(title=title, filename=filename)
    assert res.category_id == expected_cat
    assert res.doc_type == expected_type
    assert 0.35 <= res.confidence <= 0.99
    assert len(res.matched_terms) >= 1


def test_categorize_unknown_document_falls_back_to_general() -> None:
    res = categorize_document(title="Miscellaneous Gazette Notice 2080")
    assert res.category_id == "general"
    assert res.category_label == "General Legislation"
    assert res.doc_type == "act"


def test_normalizers_and_in_memory_filter_helpers() -> None:
    assert normalize_category_id("Criminal & Justice") == "criminal_and_justice"
    assert normalize_category_id("criminal_and_justice") == "criminal_and_justice"
    assert normalize_category_id("all") is None
    assert normalize_category_id("nonexistent_bucket") is None

    assert normalize_doc_type("Regulations") == "regulation"
    assert normalize_doc_type("code") == "code"
    assert normalize_doc_type("all") is None
    assert detect_document_instrument_type(title="Nepal Rastra Bank Directive, 2080") == "directive"

    sample_docs = [
        {"id": "a", "title": "Constitution of Nepal, 2015", "doc_category": "constitution"},
        {"id": "b", "title": "Civil Aviation Security Rules, 2016", "doc_category": "rule"},
        {"id": "c", "title": "Securities Act, 2007", "doc_category": "act"},
    ]
    cats = list_categories(sample_docs, include_empty=False)
    cat_map = {c["id"]: c["count"] for c in cats}
    assert cat_map == {
        "constitutional_and_governance": 1,
        "banking_and_finance": 1,
        "aviation_and_transport": 1,
    }

    assert [d["id"] for d in filter_documents(sample_docs, category="aviation_and_transport")] == ["b"]
    assert [d["id"] for d in filter_documents(sample_docs, doc_type="rule")] == ["b"]
    assert [d["id"] for d in filter_documents(sample_docs, query="securities")] == ["c"]
    assert filter_documents(sample_docs, category="invalid_cat") == []

    enriched = enrich_document_with_category(sample_docs[1])
    assert enriched["category"] == "aviation_and_transport"
    assert enriched["doc_type_label"] == "Rule"
