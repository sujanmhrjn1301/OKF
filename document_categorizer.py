"""
document_categorizer.py -- Reusable Legal Document Categorizer for Lexi Nepal.

Provides deterministic, zero-external-dependency classification and filtering
for Nepali statutory documents across two orthogonal dimensions:

1. Subject/domain category (`category`):
   e.g. constitutional_and_governance, criminal_and_justice, cyber_and_digital,
   banking_and_finance, aviation_and_transport, building_and_infrastructure,
   civil_and_commercial, general.

2. Legal instrument type (`doc_type` / `doc_category`):
   constitution, code, act, regulation, rule, directive, other.

Designed to be imported anywhere in the backend (API routes, ingestion scripts,
admin approval workflows, user uploads, and tests).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CategoryDefinition:
    id: str
    label: str
    description: str
    priority: int
    title_patterns: tuple[str, ...] = field(default_factory=tuple)
    keywords: tuple[str, ...] = field(default_factory=tuple)


DOCUMENT_CATEGORIES: tuple[CategoryDefinition, ...] = (
    CategoryDefinition(
        id="constitutional_and_governance",
        label="Constitutional & Governance",
        description="Constitution, fundamental rights, public bodies, privacy, and right to information.",
        priority=1,
        title_patterns=(
            r"\bconstitution\b",
            r"\bright\s+to\s+information\b",
            r"\bprivacy\s+act\b",
            r"\bpublic\s+service\b",
            r"\bgood\s+governance\b",
            r"\blocal\s+government\b",
            r"\belection\b",
        ),
        keywords=(
            "constitution",
            "fundamental rights",
            "federal",
            "legislature",
            "judiciary",
            "executive",
            "public body",
            "public bodies",
            "information officer",
            "disclosure",
            "personal privacy",
            "bodily privacy",
            "residence privacy",
            "data protection",
            "citizenship",
            "sovereignty",
        ),
    ),
    CategoryDefinition(
        id="criminal_and_justice",
        label="Criminal & Justice",
        description="Penal code, criminal procedure, investigation, bail, narcotics, and offences.",
        priority=2,
        title_patterns=(
            r"\bpenal\b",
            r"\bcriminal\s+procedure\b",
            r"\bnarcotic\s+drugs?\b",
            r"\bcrime\b",
            r"\bcorrectional\b",
            r"\bevidence\s+act\b",
            r"\bextradition\b",
        ),
        keywords=(
            "penal",
            "criminal",
            "offence",
            "offences",
            "punishment",
            "imprisonment",
            "arrest",
            "detention",
            "remand",
            "bail",
            "prosecution",
            "trial",
            "homicide",
            "theft",
            "narcotic",
            "psychotropic",
            "trafficking",
            "investigation",
            "charge sheet",
        ),
    ),
    CategoryDefinition(
        id="cyber_and_digital",
        label="Cyber & Digital Commerce",
        description="Electronic transactions, digital signatures, cyber offences, and e-commerce.",
        priority=3,
        title_patterns=(
            r"\belectronic\s+transactions?\b",
            r"\belectronic\s+commerce\b",
            r"\be-?commerce\b",
            r"\bcyber\b",
            r"\binformation\s+technology\b",
            r"\btelecommunication\b",
        ),
        keywords=(
            "electronic record",
            "electronic records",
            "digital signature",
            "cyber",
            "e-commerce",
            "electronic commerce",
            "online marketplace",
            "online marketplaces",
            "electronic governance",
            "certifying authority",
            "computer system",
            "intermediary",
            "seller duties",
        ),
    ),
    CategoryDefinition(
        id="banking_and_finance",
        label="Banking, Finance & Securities",
        description="Banking offences, anti-money laundering, securities markets, and financial institutions.",
        priority=4,
        title_patterns=(
            r"\bbanking\s+offence\b",
            r"\basset\s+laundering\b",
            r"\bmoney\s+laundering\b",
            r"\bsecurities\b",
            r"\bmerchant\s+banker\b",
            r"\bcentral\s+depository\b",
            r"\bcentral\s+bank\b",
            r"\bnepal\s+rastra\s+bank\b",
            r"\bbank\s+and\s+financial\b",
            r"\binsurance\b",
            r"\bforeign\s+exchange\b",
        ),
        keywords=(
            "banking",
            "cheque dishonour",
            "unauthorized credit",
            "financial institution",
            "asset laundering",
            "money laundering",
            "securities",
            "stock exchange",
            "merchant banker",
            "central depository",
            "dematerialized",
            "credit",
            "loan",
            "collateral",
            "monetary",
            "sebon",
            "rastra bank",
        ),
    ),
    CategoryDefinition(
        id="aviation_and_transport",
        label="Aviation & Transport",
        description="Civil aviation, airport security, air transport authority, and transport regulations.",
        priority=5,
        title_patterns=(
            r"\bcivil\s+aviation\b",
            r"\baviation\b",
            r"\bair\s+transport\b",
            r"\bmotor\s+vehicle\b",
            r"\btransport\s+management\b",
        ),
        keywords=(
            "aviation",
            "aircraft",
            "airport",
            "aerodrome",
            "airspace",
            "air navigation",
            "civil aviation authority",
            "flight",
            "pilot",
            "airline",
            "aviation security",
            "motor vehicle",
        ),
    ),
    CategoryDefinition(
        id="building_and_infrastructure",
        label="Building & Infrastructure",
        description="National building codes, architectural design standards, urban planning, and construction.",
        priority=6,
        title_patterns=(
            r"\bnbc\s*[\-_]?\s*\d+\b",
            r"\bbuilding\s+code\b",
            r"\barchitectural\s+design\b",
            r"\bbuilding\s+act\b",
            r"\binfrastructure\b",
            r"\btown\s+development\b",
            r"\bpublic\s+roads?\b",
        ),
        keywords=(
            "building code",
            "architectural design",
            "structural design",
            "seismic",
            "construction",
            "ventilation",
            "staircase",
            "occupancy",
            "fire safety",
            "floor area",
            "setback",
            "urban planning",
        ),
    ),
    CategoryDefinition(
        id="civil_and_commercial",
        label="Civil & Commercial",
        description="Civil code, contracts, companies, labor, taxation, land, and consumer protection.",
        priority=7,
        title_patterns=(
            r"\bcivil\s+code\b",
            r"\bcompan(y|ies)\s+act\b",
            r"\bcontract\b",
            r"\blabou?r\s+act\b",
            r"\bincome\s+tax\b",
            r"\bvalue\s+added\s+tax\b",
            r"\bconsumer\s+protection\b",
            r"\bindustrial\s+enterprises?\b",
            r"\bproperty\b",
            r"\bland\s+act\b",
            r"\bcopyright\b",
            r"\bpatent\b",
        ),
        keywords=(
            "civil code",
            "contract",
            "company",
            "shareholder",
            "director",
            "labour",
            "labor",
            "employment",
            "taxation",
            "consumer protection",
            "property",
            "tenancy",
            "inheritance",
            "marriage",
            "divorce",
            "copyright",
            "trademark",
        ),
    ),
    CategoryDefinition(
        id="general",
        label="General Legislation",
        description="Other statutory instruments and miscellaneous legal documents.",
        priority=99,
        title_patterns=(),
        keywords=(),
    ),
)

DOCUMENT_TYPES: dict[str, str] = {
    "constitution": "Constitution",
    "code": "Code",
    "act": "Act",
    "regulation": "Regulation",
    "rule": "Rule",
    "directive": "Directive",
    "other": "Other",
}

_CATEGORY_BY_ID: dict[str, CategoryDefinition] = {c.id: c for c in DOCUMENT_CATEGORIES}
_CATEGORY_BY_LABEL: dict[str, CategoryDefinition] = {
    c.label.lower(): c for c in DOCUMENT_CATEGORIES
}

_COMPILED_TITLE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    c.id: tuple(re.compile(pat, re.IGNORECASE) for pat in c.title_patterns)
    for c in DOCUMENT_CATEGORIES
}

_COMPILED_KEYWORD_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    c.id: tuple(
        (kw, re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE))
        for kw in c.keywords
    )
    for c in DOCUMENT_CATEGORIES
}


@dataclass(frozen=True)
class CategorizationResult:
    category_id: str
    category_label: str
    doc_type: str
    confidence: float
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    secondary_categories: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category_id,
            "category_label": self.category_label,
            "doc_type": self.doc_type,
            "doc_type_label": DOCUMENT_TYPES.get(self.doc_type, "Other"),
            "confidence": self.confidence,
            "matched_terms": list(self.matched_terms),
            "secondary_categories": list(self.secondary_categories),
        }


def get_category_definition(category_id: str | None) -> CategoryDefinition:
    """Return the canonical CategoryDefinition, falling back to 'general'."""
    norm = normalize_category_id(category_id)
    if norm and norm in _CATEGORY_BY_ID:
        return _CATEGORY_BY_ID[norm]
    return _CATEGORY_BY_ID["general"]


def normalize_category_id(raw: str | None) -> str | None:
    """Normalize a category ID or label to a canonical category ID, or None if invalid/all."""
    if not raw:
        return None
    clean = re.sub(r"\s+", " ", str(raw).strip()).lower()
    if not clean or clean == "all":
        return None
    if clean in _CATEGORY_BY_ID:
        return clean
    if clean in _CATEGORY_BY_LABEL:
        return _CATEGORY_BY_LABEL[clean].id
    slug = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    if slug in _CATEGORY_BY_ID:
        return slug
    return None


def normalize_doc_type(raw: str | None) -> str | None:
    """Normalize a legal instrument type (act, code, regulation, etc.), or None if invalid/all."""
    if not raw:
        return None
    clean = str(raw).strip().lower()
    if not clean or clean == "all":
        return None
    if clean in DOCUMENT_TYPES:
        return clean
    if clean.endswith("s") and clean[:-1] in DOCUMENT_TYPES:
        return clean[:-1]
    return None


def detect_document_instrument_type(
    *,
    title: str = "",
    filename: str = "",
    content_sample: str = "",
    fallback: str = "act",
) -> str:
    """Detect whether a legal document is a constitution, code, regulation, rule, directive, or act."""
    header = f"{title} {filename}".strip()
    if re.search(r"\bconstitution\b", header, re.IGNORECASE):
        return "constitution"
    if re.search(r"\b(regulations?|niyamawali)\b", header, re.IGNORECASE):
        return "regulation"
    if re.search(r"\brules?\b", header, re.IGNORECASE):
        return "rule"
    if re.search(r"\b(directives?|guidelines?|procedures?\s+manual)\b", header, re.IGNORECASE):
        return "directive"
    if re.search(r"\b(code|samhita|sanhita|nbc[\s\-_]*\d+)\b", header, re.IGNORECASE):
        return "code"
    if re.search(r"\b(act|ain)\b", header, re.IGNORECASE):
        return "act"

    sample = (content_sample or "")[:2000]
    if re.search(r"\bconstitution\s+of\s+nepal\b", sample, re.IGNORECASE):
        return "constitution"
    if re.search(r"\bin\s+exercise\s+of\s+the\s+powers?\s+conferred\b", sample, re.IGNORECASE):
        return "regulation"
    if re.search(r"\b(rule\s+1\b|short\s+title\s+and\s+commencement.*rules)\b", sample, re.IGNORECASE | re.DOTALL):
        return "rule"
    if re.search(r"\b(penal\s+code|civil\s+code|criminal\s+procedure\s+code|building\s+code)\b", sample, re.IGNORECASE):
        return "code"

    norm_fallback = normalize_doc_type(fallback)
    return norm_fallback or "act"


def categorize_document(
    *,
    title: str = "",
    summary: str = "",
    filename: str = "",
    content_sample: str = "",
    doc_category: str | None = None,
) -> CategorizationResult:
    """
    Classify a legal document into a canonical domain category and instrument type.

    Weighted scoring:
    - Title/filename regex pattern match: +6
    - Title/filename keyword match: +3
    - Summary keyword match: +2
    - Content sample keyword match: +1
    """
    title_text = re.sub(r"[_-]+", " ", f"{title or ''} {filename or ''}").strip()
    summary_text = (summary or "").strip()
    sample_text = (content_sample or "")[:4000]

    scores: dict[str, int] = {}
    matches: dict[str, list[str]] = {}

    for cat in DOCUMENT_CATEGORIES:
        if cat.id == "general":
            continue
        score = 0
        matched: list[str] = []

        for pat in _COMPILED_TITLE_PATTERNS[cat.id]:
            m = pat.search(title_text)
            if m:
                score += 6
                matched.append(m.group(0).strip().lower())

        for kw, kw_re in _COMPILED_KEYWORD_PATTERNS[cat.id]:
            if title_text and kw_re.search(title_text):
                score += 3
                matched.append(kw)
            elif summary_text and kw_re.search(summary_text):
                score += 2
                matched.append(kw)
            elif sample_text and kw_re.search(sample_text):
                score += 1
                matched.append(kw)

        if score > 0:
            scores[cat.id] = score
            matches[cat.id] = list(dict.fromkeys(matched))

    doc_type = normalize_doc_type(doc_category) or detect_document_instrument_type(
        title=title,
        filename=filename,
        content_sample=sample_text,
    )

    if not scores:
        general = _CATEGORY_BY_ID["general"]
        return CategorizationResult(
            category_id=general.id,
            category_label=general.label,
            doc_type=doc_type,
            confidence=0.25,
            matched_terms=(),
            secondary_categories=(),
        )

    ranked = sorted(
        scores.items(),
        key=lambda kv: (-kv[1], _CATEGORY_BY_ID[kv[0]].priority),
    )
    best_id, best_score = ranked[0]
    total_score = sum(scores.values())
    confidence = round(min(0.99, max(0.35, best_score / max(total_score, 6))), 2)
    secondary = tuple(cid for cid, sc in ranked[1:3] if sc >= 2)

    best_def = _CATEGORY_BY_ID[best_id]
    return CategorizationResult(
        category_id=best_def.id,
        category_label=best_def.label,
        doc_type=doc_type,
        confidence=confidence,
        matched_terms=tuple(matches.get(best_id, [])[:8]),
        secondary_categories=secondary,
    )


def enrich_document_with_category(doc: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a document dict guaranteed to include canonical category & type metadata."""
    enriched = dict(doc)
    existing_cat = normalize_category_id(doc.get("category"))
    if existing_cat:
        cat_def = _CATEGORY_BY_ID[existing_cat]
        cat_id = cat_def.id
        cat_label = cat_def.label
    else:
        result = categorize_document(
            title=str(doc.get("title") or ""),
            summary=str(doc.get("summary") or doc.get("description") or ""),
            filename=str(doc.get("filename") or ""),
            doc_category=doc.get("doc_category"),
        )
        cat_id = result.category_id
        cat_label = result.category_label

    norm_type = normalize_doc_type(doc.get("doc_category")) or detect_document_instrument_type(
        title=str(doc.get("title") or ""),
        filename=str(doc.get("filename") or ""),
    )
    enriched["category"] = cat_id
    enriched["category_label"] = cat_label
    enriched["doc_category"] = norm_type
    enriched["doc_type_label"] = DOCUMENT_TYPES.get(norm_type, "Other")
    return enriched


def list_categories(
    documents: list[dict[str, Any]] | None = None,
    *,
    include_empty: bool = True,
) -> list[dict[str, Any]]:
    """List canonical categories, optionally enriched with document counts."""
    counts: dict[str, int] = {c.id: 0 for c in DOCUMENT_CATEGORIES}
    if documents is not None:
        for doc in documents:
            enriched = enrich_document_with_category(doc)
            cid = enriched["category"]
            counts[cid] = counts.get(cid, 0) + 1

    items: list[dict[str, Any]] = []
    for cat in DOCUMENT_CATEGORIES:
        cnt = counts.get(cat.id, 0)
        if documents is not None and not include_empty and cnt == 0:
            continue
        items.append(
            {
                "id": cat.id,
                "label": cat.label,
                "description": cat.description,
                "count": cnt,
            }
        )
    return items


def filter_documents(
    documents: list[dict[str, Any]],
    *,
    category: str | None = None,
    doc_type: str | None = None,
    query: str | None = None,
) -> list[dict[str, Any]]:
    """Filter a list of document dicts by canonical category, instrument type, and/or text query."""
    target_cat = normalize_category_id(category)
    if category and category.strip().lower() != "all" and target_cat is None:
        return []

    target_type = normalize_doc_type(doc_type)
    if doc_type and doc_type.strip().lower() != "all" and target_type is None:
        return []

    q = (query or "").strip().lower()
    results: list[dict[str, Any]] = []
    for raw_doc in documents:
        doc = enrich_document_with_category(raw_doc)
        if target_cat and doc["category"] != target_cat:
            continue
        if target_type and doc["doc_category"] != target_type:
            continue
        if q:
            haystack = " ".join(
                str(doc.get(k) or "")
                for k in ("title", "short_title", "summary", "description", "category_label", "doc_category")
            ).lower()
            if q not in haystack:
                continue
        results.append(doc)
    return results
