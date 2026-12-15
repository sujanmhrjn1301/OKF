"""
domain_downloader.py -- Domain-based NKP Popular Case Downloader for Lexi Nepal.

Discovers the most-viewed Supreme Court of Nepal (NKP) precedents across 15
comprehensive Nepali legal domains (mapped from Nepal Law Commission volumes &
Supreme Court litigation practice), ranks candidates by live NKP view count,
selects up to N (default: 7) unique cases per domain (taking all available if
a domain has fewer than N), and optionally translates + generates English &
Devanagari PDFs using the 2-agent pipeline in nkp_scraper.py.

Examples:
  # 1. List all 15 supported legal domains:
  python case-scrape/domain_downloader.py --list-domains

  # 2. Preview top 7 most-viewed cases per domain (FREE, zero LLM calls):
  python case-scrape/domain_downloader.py --per-domain 7 --discover-only

  # 3. Download, translate & export English + Nepali PDFs for specific domains:
  python case-scrape/domain_downloader.py --domains banking_and_finance criminal_and_justice --per-domain 7 --pdf --raw-pdf

  # 4. Run all 15 domains (up to 7 most-viewed cases each):
  python case-scrape/domain_downloader.py --per-domain 7 --pdf --raw-pdf
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import nkp_scraper  # noqa: E402

DOMAIN_SELECTION_PATH = nkp_scraper.OUTPUT_DIR / "domain_selection.json"


@dataclass(frozen=True)
class LegalDomain:
    id: str
    label: str
    keywords_ne: tuple[str, ...]
    mudda_type: str | None = None


NEPAL_LEGAL_DOMAINS: tuple[LegalDomain, ...] = (
    LegalDomain(
        id="constitutional_and_writs",
        label="Constitutional Law, Writs & Fundamental Rights",
        keywords_ne=("मौलिक हक", "संविधान", "उत्प्रेषण", "परमादेश", "बन्दीप्रत्यक्षीकरण"),
    ),
    LegalDomain(
        id="criminal_and_narcotics",
        label="Criminal Law, Homicide, Bail & Narcotics",
        keywords_ne=("कर्तव्य ज्यान", "लागु औषध", "डाँका", "धरौटी", "फौजदारी कार्यविधि"),
    ),
    LegalDomain(
        id="women_children_and_gender",
        label="Women, Children & Gender Justice",
        keywords_ne=("जबर्जस्ती करणी", "मानव बेचबिखन", "बालविवाह", "घरेलु हिंसा", "नाबालक"),
    ),
    LegalDomain(
        id="family_and_succession",
        label="Family, Maintenance & Succession Law",
        keywords_ne=("अंश", "मानाचामल", "सम्बन्ध विच्छेद", "बकसपत्र", "अपुताली"),
    ),
    LegalDomain(
        id="land_property_and_tenancy",
        label="Land, Property, Tenancy & Guthi Law",
        keywords_ne=("मोही", "जग्गा दर्ता", "लिखत बदर", "जग्गा प्राप्ति", "गुठी"),
    ),
    LegalDomain(
        id="civil_contract_and_tort",
        label="Civil, Contract, Debt & Compensation",
        keywords_ne=("करार", "लेनदेन", "क्षतिपूर्ति", "देवानी कार्यविधि"),
    ),
    LegalDomain(
        id="banking_finance_and_aml",
        label="Banking, Finance, Insurance & Money Laundering",
        keywords_ne=("बैंकिङ कसुर", "चेक अनादर", "सम्पत्ति शुद्धीकरण", "धितोपत्र", "बीमा"),
    ),
    LegalDomain(
        id="corporate_ip_and_consumer",
        label="Corporate, Commerce, IP & Consumer Protection",
        keywords_ne=("कम्पनी", "दामासाही", "ट्रेडमार्क", "प्रतिलिपि अधिकार", "उपभोक्ता"),
    ),
    LegalDomain(
        id="tax_customs_and_revenue",
        label="Tax, Customs & Revenue Law",
        keywords_ne=("आयकर", "मूल्य अभिवृद्धि कर", "भन्सार", "राजश्व चुहावट", "कर निर्धारण"),
    ),
    LegalDomain(
        id="labor_and_civil_service",
        label="Labor, Employment & Civil Service",
        keywords_ne=("श्रम", "निजामती सेवा", "बर्खास्त", "वैदेशिक रोजगार", "तलब भत्ता"),
    ),
    LegalDomain(
        id="cyber_media_privacy_rti",
        label="Cyber, Media, Privacy & Right to Information",
        keywords_ne=("विद्युतीय कारोबार", "साइबर", "गोपनीयता", "सूचनाको हक", "गाली बेइज्जती"),
    ),
    LegalDomain(
        id="anti_corruption_and_governance",
        label="Anti-Corruption & Good Governance",
        keywords_ne=("भ्रष्टाचार", "अख्तियार", "गैरकानूनी सम्पत्ति", "घुस", "अख्तियार दुरुपयोग"),
    ),
    LegalDomain(
        id="admin_local_and_elections",
        label="Administrative, Local Governance, Citizenship & Elections",
        keywords_ne=("स्थानीय तह", "निर्वाचन", "नागरिकता", "नगरपालिका", "सार्वजनिक प्रशासन"),
    ),
    LegalDomain(
        id="procurement_construction_transport",
        label="Public Procurement, Construction, Transport & Aviation",
        keywords_ne=("सार्वजनिक खरिद", "निर्माण ठेक्का", "सवारी ज्यान", "नागरिक उड्डयन", "यातायात"),
    ),
    LegalDomain(
        id="environment_water_health_education",
        label="Environment, Forests, Water, Health & Education",
        keywords_ne=("वातावरण", "वन", "जलविद्युत", "चिकित्सा", "विश्वविद्यालय"),
    ),
)

DOMAIN_BY_ID: dict[str, LegalDomain] = {d.id: d for d in NEPAL_LEGAL_DOMAINS}


def search_nkp_candidates(
    domain: LegalDomain,
    *,
    pool_size: int = 20,
    delay: float = 1.5,
) -> list[int]:
    """Query nkp.gov.np/advance_search across a domain's Nepali keywords and return unique candidate IDs."""
    found_ids: list[int] = []
    seen: set[int] = set()

    for kw_idx, keyword in enumerate(domain.keywords_ne):
        if len(found_ids) >= pool_size:
            break
        params: dict[str, str] = {"keywords": keyword, "Submit": "खोज्नुहोस्"}
        if domain.mudda_type and kw_idx == 0:
            params["mudda_type"] = domain.mudda_type

        try:
            resp = nkp_scraper._SESSION.get(
                f"{nkp_scraper.BASE_URL}/advance_search",
                params=params,
                timeout=30,
            )
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
        except Exception as exc:
            print(f"    [WARN] Search failed for '{keyword}': {exc}")
            continue

        soup = BeautifulSoup(resp.text, "lxml")
        # Exclude sidebar widgets (Latest / Most Viewed) if present by targeting main search result column
        main_area = soup.select_one("div.col-md-8") or soup
        for a in main_area.find_all("a", href=True):
            m = re.search(r"full_detail/(\d+)", a["href"])
            if not m:
                continue
            pid = int(m.group(1))
            if pid not in seen:
                seen.add(pid)
                found_ids.append(pid)
                if len(found_ids) >= pool_size:
                    break

        if delay > 0:
            time.sleep(delay)

    return found_ids


def _load_or_scrape_raw(pid: int, *, delay: float, overwrite: bool) -> dict[str, Any] | None:
    raw_path = nkp_scraper.RAW_JSON_DIR / f"nkp_{pid}.json"
    if raw_path.exists() and not overwrite:
        data = json.loads(raw_path.read_text(encoding="utf-8"))
        # Backfill view_count on older cached raw JSONs if missing
        if "view_count" not in data:
            raw_meta = str(data.get("raw_meta_ne") or "")
            dm = re.search(r"([०-९0-9]{4}[/।.-][०-९0-9]{1,2}[/।.-][०-९0-9]{1,2})", raw_meta)
            tail = raw_meta[dm.end():] if dm else raw_meta
            vm = re.search(r"([०-९0-9]+)", tail)
            data["view_count"] = int(nkp_scraper._to_ascii_digits(vm.group(1))) if vm else 0
            raw_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data

    try:
        data = nkp_scraper.scrape_nkp_case(pid)
    except Exception as exc:
        print(f"    [WARN] Failed to fetch NKP ID {pid}: {exc}")
        return None
    if not data:
        return None
    raw_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if delay > 0:
        time.sleep(delay)
    return data


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Discover and download the most-viewed NKP cases across all 15 Nepali legal domains."
    )
    parser.add_argument(
        "--list-domains",
        action="store_true",
        help="Print all 15 supported legal domain IDs and exit.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["all"],
        help="Domain IDs to process, or 'all' for all 15 domains (default: all).",
    )
    parser.add_argument(
        "--per-domain",
        type=int,
        default=7,
        help="Target number of most-viewed cases per domain (default: 7; takes all available if fewer).",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=20,
        help="How many search candidates to inspect per domain for view-count ranking (default: 20).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Polite delay in seconds between HTTP requests to nkp.gov.np (default: 1.5).",
    )
    parser.add_argument(
        "--discover-only",
        action="store_true",
        help="Only discover, scrape raw Nepali JSON, and rank top N per domain (zero LLM calls).",
    )
    parser.add_argument("--translate", action="store_true", help="Translate selected top cases to Legal English.")
    parser.add_argument("--pdf", action="store_true", help="Generate clean English PDFs (implies --translate).")
    parser.add_argument("--raw-pdf", action="store_true", help="Generate original Devanagari (Nepali) PDFs.")
    parser.add_argument("--overwrite", action="store_true", help="Re-scrape/re-translate even if cached.")

    args = parser.parse_args()

    if args.list_domains:
        print("Supported Nepal Legal Domains (15):\n")
        for idx, d in enumerate(NEPAL_LEGAL_DOMAINS, start=1):
            print(f"  {idx:2d}. {d.id:<36} | {d.label}")
        return 0

    if "all" in args.domains:
        selected_domains = list(NEPAL_LEGAL_DOMAINS)
    else:
        invalid = [d for d in args.domains if d not in DOMAIN_BY_ID]
        if invalid:
            parser.error(f"Unknown domain(s): {invalid}. Run --list-domains to see valid IDs.")
        selected_domains = [DOMAIN_BY_ID[d] for d in dict.fromkeys(args.domains)]

    do_translate = (args.translate or args.pdf) and not args.discover_only
    nkp_scraper.RAW_JSON_DIR.mkdir(parents=True, exist_ok=True)
    if do_translate:
        nkp_scraper.EN_JSON_DIR.mkdir(parents=True, exist_ok=True)
    if args.pdf and not args.discover_only:
        nkp_scraper.PDF_DIR.mkdir(parents=True, exist_ok=True)
    if args.raw_pdf and not args.discover_only:
        nkp_scraper.RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)

    index_map = nkp_scraper._load_index()
    globally_assigned_ids: set[int] = set()
    domain_manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "per_domain_target": args.per_domain,
        "domains": {},
    }

    for d_idx, domain in enumerate(selected_domains, start=1):
        print(f"\n{'=' * 70}")
        print(f"[{d_idx}/{len(selected_domains)}] DOMAIN: {domain.label} ({domain.id})")
        print(f"{'=' * 70}")

        candidate_ids = search_nkp_candidates(
            domain,
            pool_size=max(args.pool_size, args.per_domain * 2),
            delay=args.delay,
        )
        print(f"  [SEARCH] Found {len(candidate_ids)} candidate case IDs on nkp.gov.np")

        scored_candidates: list[dict[str, Any]] = []
        for pid in candidate_ids:
            if pid in globally_assigned_ids:
                continue
            raw_data = _load_or_scrape_raw(pid, delay=args.delay, overwrite=args.overwrite)
            if not raw_data:
                continue
            if nkp_scraper.is_editorial_notice_only(raw_data):
                print(f"    [SKIP] NKP ID {pid} is an editorial review notice only (no full judgment).")
                continue
            scored_candidates.append(raw_data)

        # Rank by live NKP view_count descending, then newer publication year BS
        scored_candidates.sort(
            key=lambda c: (int(c.get("view_count") or 0), int(c.get("year_bs") or 0)),
            reverse=True,
        )
        winners = scored_candidates[: args.per_domain]
        for w in winners:
            globally_assigned_ids.add(int(w["nkp_page_id"]))

        print(
            f"  [SELECTED] Top {len(winners)}/{args.per_domain} most-viewed cases "
            f"(views: {[int(w.get('view_count') or 0) for w in winners]})"
        )
        if len(winners) < args.per_domain:
            print(f"  [NOTE] Only {len(winners)} unique matching case(s) available on NKP for this domain.")

        domain_entries: list[dict[str, Any]] = []
        for rank, case_data in enumerate(winners, start=1):
            pid = int(case_data["nkp_page_id"])
            raw_path = nkp_scraper.RAW_JSON_DIR / f"nkp_{pid}.json"
            en_path = nkp_scraper.EN_JSON_DIR / f"nkp_{pid}_en.json"
            print(
                f"    #{rank} NKP {case_data.get('decision_no') or '?'} (id={pid}, "
                f"views={case_data.get('view_count', 0)}) — {case_data.get('raw_title_ne')}"
            )

            entry: dict[str, Any] = {
                "rank": rank,
                "domain_id": domain.id,
                "nkp_page_id": pid,
                "decision_no": case_data.get("decision_no", ""),
                "year_bs": case_data.get("year_bs", ""),
                "decision_date_bs": case_data.get("decision_date_bs", ""),
                "view_count": int(case_data.get("view_count") or 0),
                "raw_title_ne": case_data.get("raw_title_ne", ""),
                "source_url": case_data.get("source_url", ""),
                "raw_json": str(raw_path.relative_to(SCRIPT_DIR)),
            }

            if args.raw_pdf and not args.discover_only:
                dec_part = f"NKP_{case_data['decision_no']}" if case_data.get("decision_no") else f"NKP_id{pid}"
                raw_pdf_path = nkp_scraper.RAW_PDF_DIR / f"{dec_part}_ne_id{pid}.pdf"
                try:
                    nkp_scraper.render_nepali_raw_pdf(case_data, raw_pdf_path)
                    entry["raw_pdf_path"] = str(raw_pdf_path.relative_to(SCRIPT_DIR))
                except Exception as exc:
                    print(f"       [ERROR] Nepali PDF failed for {pid}: {exc}")

            en_case: dict[str, Any] | None = None
            if do_translate:
                if en_path.exists() and not args.overwrite:
                    en_case = json.loads(en_path.read_text(encoding="utf-8"))
                    print(f"       [CACHE] English JSON ready: {en_case.get('case_title')}")
                else:
                    try:
                        en_case = nkp_scraper.translate_case_to_english(case_data)
                        en_case["domain_id"] = domain.id
                        en_path.write_text(json.dumps(en_case, ensure_ascii=False, indent=2), encoding="utf-8")
                        print(f"       [TRANSLATED] {en_case.get('case_title')}")
                    except Exception as exc:
                        print(f"       [ERROR] Translation failed for {pid}: {exc}")
                        en_case = None

                if en_case:
                    entry["case_title_en"] = en_case.get("case_title", "")
                    entry["subject_en"] = en_case.get("subject", "")
                    entry["english_json"] = str(en_path.relative_to(SCRIPT_DIR))

            if args.pdf and not args.discover_only and en_case:
                dec_part = f"NKP_{en_case['decision_no']}" if en_case.get("decision_no") else f"NKP_id{pid}"
                subj_part = nkp_scraper._safe_slug(en_case.get("subject") or en_case.get("case_title") or "")
                pdf_path = nkp_scraper.PDF_DIR / f"{dec_part}_{subj_part}_id{pid}.pdf"
                try:
                    nkp_scraper.render_english_pdf(en_case, pdf_path)
                    entry["pdf_path"] = str(pdf_path.relative_to(SCRIPT_DIR))
                    print(f"       [PDF] Saved -> {pdf_path.name}")
                except Exception as exc:
                    print(f"       [ERROR] English PDF failed for {pid}: {exc}")

            domain_entries.append(entry)
            index_map[str(pid)] = entry

        domain_manifest["domains"][domain.id] = {
            "label": domain.label,
            "requested": args.per_domain,
            "selected_count": len(domain_entries),
            "cases": domain_entries,
        }
        nkp_scraper._update_index(index_map)
        DOMAIN_SELECTION_PATH.write_text(
            json.dumps(domain_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    total_selected = sum(d["selected_count"] for d in domain_manifest["domains"].values())
    print(f"\nDone! Selected {total_selected} unique cases across {len(selected_domains)} domain(s).")
    print(f"Manifest saved -> {DOMAIN_SELECTION_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
