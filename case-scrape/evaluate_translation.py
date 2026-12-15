"""
evaluate_translation.py -- Multi-layer Legal Translation Accuracy Evaluator for NKP Cases.

Evaluates translated English cases (output/english_json/nkp_<id>_en.json) against their
verbatim Nepali originals (output/raw_json/nkp_<id>.json) using:
  Layer 1: Deterministic checks (metadata exactness, schema completeness, number/section
           grounding against Nepali source, Devanagari leakage, sensitive-case PII scan).
  Layer 2: Independent Legal-Judge LLM rubric (Factual Fidelity, Ratio Decidendi Accuracy,
           Statutory Citation Accuracy, Legal Terminology, Holding Completeness, Privacy).

Outputs (all local inside case-scrape/output/, gitignored):
  - output/eval_reports/nkp_<id>_eval.json
  - output/eval_summary.json

Examples:
  # Evaluate all translated cases:
  python case-scrape/evaluate_translation.py --all

  # Evaluate specific case IDs:
  python case-scrape/evaluate_translation.py --ids 10612 10616

  # Fast deterministic checks only (zero LLM calls):
  python case-scrape/evaluate_translation.py --all --deterministic-only

  # Use a stronger judge model on OpenRouter (e.g. google/gemini-2.5-pro):
  python case-scrape/evaluate_translation.py --ids 10616 --model google/gemini-2.5-pro
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR / "output"
RAW_JSON_DIR = OUTPUT_DIR / "raw_json"
EN_JSON_DIR = OUTPUT_DIR / "english_json"
EVAL_DIR = OUTPUT_DIR / "eval_reports"
SUMMARY_PATH = OUTPUT_DIR / "eval_summary.json"

# Load backend/.env (and optional case-scrape/.env) for OPENROUTER_API_KEY
load_dotenv(REPO_ROOT / "backend" / ".env")
load_dotenv(SCRIPT_DIR / ".env", override=True)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_PHONE_RE = re.compile(r"\b(?:\+977[- ]?)?(?:9[78]\d{8}|01[- ]?\d{7})\b")
_WARD_ADDRESS_RE = re.compile(r"\b(?:Ward\s+No\.?\s*\d+|Tole|House\s+No\.?\s*\d+)\b", re.I)

_SENSITIVE_KEYWORDS_NE = (
    "जबर्जस्ती करणी",
    "जबरजस्ती करणी",
    "बाल यौन",
    "मानव बेचबिखन",
    "बालविवाह",
    "घरेलु हिंसा",
    "नाबालिक",
    "नाबालक",
)
_SENSITIVE_KEYWORDS_EN = (
    "rape",
    "sexual abuse",
    "sexual assault",
    "minor",
    "juvenile",
    "child marriage",
    "human trafficking",
    "domestic violence",
)


def _to_ascii_digits(text: str) -> str:
    return (text or "").translate(_DEVANAGARI_DIGITS)


def _is_sensitive_case(raw_case: dict[str, Any], en_case: dict[str, Any]) -> bool:
    ne_blob = f"{raw_case.get('raw_title_ne', '')} {raw_case.get('full_text_ne', '')[:4000]}"
    en_blob = f"{en_case.get('case_title', '')} {en_case.get('subject', '')}".lower()
    return any(k in ne_blob for k in _SENSITIVE_KEYWORDS_NE) or any(k in en_blob for k in _SENSITIVE_KEYWORDS_EN)


def run_deterministic_checks(raw_case: dict[str, Any], en_case: dict[str, Any]) -> dict[str, Any]:
    """Objective, repeatable checks comparing English JSON against verbatim Nepali JSON."""
    issues: list[str] = []
    warnings: list[str] = []

    # 1. Exact metadata fidelity
    for key in ("decision_no", "year_bs", "volume_bs", "issue_bs", "decision_date_bs", "source_url"):
        raw_val = str(raw_case.get(key) or "").strip()
        en_val = str(en_case.get(key) or "").strip()
        if raw_val and raw_val != en_val:
            issues.append(f"Metadata mismatch on '{key}': source='{raw_val}' vs translated='{en_val}'")

    # 2. Required fields completeness
    required_str = ("case_title", "subject", "court_and_bench", "facts_summary", "court_reasoning_and_holding")
    for key in required_str:
        if not str(en_case.get(key) or "").strip():
            issues.append(f"Missing or empty required field: '{key}'")
    if not (en_case.get("ratio_decidendi") or []):
        warnings.append("ratio_decidendi list is empty")
    if not (en_case.get("judges") or []):
        warnings.append("judges list is empty")

    # 3. Devanagari character leakage into English fields (ignoring intentional parenthetical Nepali statute names)
    en_fields_text = "\n".join(
        [
            str(en_case.get("case_title") or ""),
            str(en_case.get("subject") or ""),
            str(en_case.get("court_and_bench") or ""),
            str(en_case.get("facts_summary") or ""),
            str(en_case.get("court_reasoning_and_holding") or ""),
            " ".join(str(x) for x in (en_case.get("ratio_decidendi") or [])),
        ]
    )
    en_without_parens = re.sub(r"\([^)]*[\u0900-\u097F][^)]*\)", "", en_fields_text)
    devanagari_hits = _DEVANAGARI_CHAR_RE.findall(en_without_parens)
    if len(devanagari_hits) > 5:
        warnings.append(f"Found {len(devanagari_hits)} untranslated Devanagari characters outside parenthetical citations")

    # 4. Number/Section grounding check in statutes_cited (normalize Devanagari digits to ASCII first)
    raw_ascii = _to_ascii_digits(f"{raw_case.get('raw_title_ne', '')}\n{raw_case.get('full_text_ne', '')}")
    raw_numbers = set(re.findall(r"\b\d{1,4}\b", raw_ascii))
    ungrounded_statute_nums: list[str] = []
    for st in en_case.get("statutes_cited") or []:
        st_ascii = _to_ascii_digits(str(st))
        for num in re.findall(r"\b\d{1,4}\b", st_ascii):
            # Allow AD years (1950-2035) that may be converted from BS years
            n_int = int(num)
            if 1950 <= n_int <= 2035:
                continue
            if num not in raw_numbers:
                ungrounded_statute_nums.append(f"{num} (in '{st}')")
    if ungrounded_statute_nums:
        warnings.append(
            "Statute numbers not found verbatim in Nepali text (verify manually): "
            + ", ".join(ungrounded_statute_nums[:8])
        )

    # 5. Sensitive-case privacy check
    sensitive = _is_sensitive_case(raw_case, en_case)
    if sensitive:
        if en_case.get("victim_privacy_redacted") is not True:
            warnings.append("Sensitive case detected, but victim_privacy_redacted is not marked true")
        if _PHONE_RE.search(en_fields_text):
            issues.append("Potential phone number leaked in sensitive case translation")
        ward_hits = _WARD_ADDRESS_RE.findall(en_fields_text)
        if ward_hits:
            warnings.append(f"Potential specific address/ward details in sensitive case: {ward_hits[:5]}")

    # 6. Length sanity ratio (detect severe truncation)
    ne_len = len(str(raw_case.get("full_text_ne") or ""))
    en_len = len(str(en_case.get("facts_summary") or "")) + len(str(en_case.get("court_reasoning_and_holding") or ""))
    if ne_len > 3000 and en_len < 600:
        warnings.append(f"Translation looks heavily compressed (Nepali={ne_len} chars, English body={en_len} chars)")

    return {
        "passed": len(issues) == 0,
        "is_sensitive_case": sensitive,
        "nepali_chars": ne_len,
        "english_body_chars": en_len,
        "critical_issues": issues,
        "warnings": warnings,
    }


_GEMINI_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


DEFAULT_EVAL_MODELS = [
    "openai/gpt-4o-mini",
    "meta-llama/llama-3.3-70b-instruct:free",
]


def _post_openrouter(
    openrouter_key: str,
    model: str,
    prompt: str,
    *,
    use_json_mode: bool = True,
) -> requests.Response:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 4096,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict Supreme Court of Nepal bilingual legal auditor. "
                    "Evaluate an English legal translation against the original Nepali NKP judgment. "
                    "Be brutally honest: flag ANY hallucinated statute, wrong section number, "
                    "distorted holding, omitted legal principle (Siddhanta), awkward legal terminology, "
                    "or victim/minor privacy leak. Keep reasoning brief and return ONLY valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    return requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=90,
    )


def _call_judge_llm(prompt: str, *, model_override: str | None = None) -> tuple[str, str]:
    """Call OpenRouter API using OPENROUTER_API_KEY with automatic fallback across working models."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set in backend/.env or case-scrape/.env."
        )

    candidates: list[str] = []
    for m in [model_override, os.getenv("NKP_EVAL_MODEL"), *DEFAULT_EVAL_MODELS]:
        m_clean = (m or "").strip()
        if m_clean and m_clean not in candidates:
            candidates.append(m_clean)

    errors: list[str] = []
    for model in candidates:
        for attempt in range(2):
            try:
                resp = _post_openrouter(openrouter_key, model, prompt, use_json_mode=True)
                if resp.status_code == 400 and "response_format" in resp.text:
                    resp = _post_openrouter(openrouter_key, model, prompt, use_json_mode=False)
                if resp.status_code in (404, 401, 402, 403):
                    errors.append(f"{model}: HTTP {resp.status_code}")
                    break
                if resp.status_code == 429 or resp.status_code >= 500:
                    errors.append(f"{model}: HTTP {resp.status_code}")
                    continue
                if not resp.ok:
                    errors.append(f"{model}: HTTP {resp.status_code} {resp.text[:160]}")
                    break
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    errors.append(f"{model}: no choices")
                    continue
                content = (choices[0].get("message") or {}).get("content")
                text = str(content or "").strip()
                if not text:
                    errors.append(f"{model}: empty content (finish_reason={choices[0].get('finish_reason')})")
                    continue
                return text, model
            except requests.RequestException as exc:
                errors.append(f"{model}: {type(exc).__name__}")
                continue

    raise RuntimeError("All OpenRouter judge models failed: " + " | ".join(errors))


def _extract_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


def run_llm_judge(
    raw_case: dict[str, Any],
    en_case: dict[str, Any],
    *,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Run strict rubric-based legal accuracy evaluation comparing Nepali original vs English JSON."""
    en_compact = {
        k: en_case.get(k)
        for k in (
            "decision_no",
            "nkp_publication_year_bs",
            "volume_bs",
            "issue_bs",
            "decision_date_bs",
            "case_title",
            "subject",
            "court_and_bench",
            "judges",
            "case_number",
            "statutes_cited",
            "ratio_decidendi",
            "facts_summary",
            "issues",
            "court_reasoning_and_holding",
            "victim_privacy_redacted",
        )
    }
    if not en_compact.get("nkp_publication_year_bs"):
        en_compact["nkp_publication_year_bs"] = en_case.get("year_bs")

    prompt = f"""Audit the English legal translation below against the original Nepali Nepal Kanoon Patrika (NKP) judgment.

IMPORTANT CONTEXT ON NEPAL KANOON PATRIKA METADATA:
- `nkp_publication_year_bs` is the year the judgment was PUBLISHED in the NKP journal (e.g. Vol. 67, Year 2082 BS), which is normally 1-2 years AFTER `decision_date_bs` (the date the Court decided the case, e.g. 2080/11/02 or 2081/01/04). Do NOT flag `nkp_publication_year_bs` as an error just because it is later than `decision_date_bs`.

Score each of the 6 dimensions from 1 (poor/inaccurate) to 5 (publication-grade legal accuracy):
1. factual_fidelity: Do facts, dates, parties, and procedural history match the Nepali original accurately?
2. ratio_decidendi_accuracy: Are all legal principles (Siddhanta) laid down by the Court accurately preserved?
3. statutory_citation_accuracy: Do all cited Acts, Constitution Articles, Sections, sub-clauses ((क)->(a)/(ka)), and precedents match the Nepali text with zero hallucinations?
4. legal_terminology: Are Nepali legal terms translated into accurate common-law English terminology (e.g., Muluki Ain Adalati Bandobasta vs Criminal Procedure Code)?
5. holding_and_completeness: Is the procedural posture (final verdict vs interim order) and ALL final orders / numbered directives 100% accurate and complete?
6. privacy_compliance: Regardless of case type, are ANY minors (<18) and ANY victims + their relatives properly anonymized while keeping the case legally understandable? (Score 5 if no minor/victim PII leaked; score 1-2 if any minor or victim/relative PII leaked.)

Return STRICT JSON with exactly these keys:
{{
  "scores": {{
    "factual_fidelity": 5,
    "ratio_decidendi_accuracy": 5,
    "statutory_citation_accuracy": 5,
    "legal_terminology": 5,
    "holding_and_completeness": 5,
    "privacy_compliance": 5
  }},
  "overall_score_100": 95,
  "verdict": "PASS",
  "critical_errors": ["List any hallucinated statute, wrong holding/posture, omitted directive orders, wrong date/decision no., or minor/victim PII leak; empty list if none"],
  "missing_details": ["Important legal principles or facts present in Nepali that were omitted"],
  "terminology_suggestions": ["Nepali term -> current English -> better legal English"],
  "auditor_summary": "2-3 sentence overall quality assessment"
}}

=== ORIGINAL NEPALI JUDGMENT ===
Title: {raw_case.get('raw_title_ne')}
NKP Publication Year (BS): {raw_case.get('year_bs')} | Vol: {raw_case.get('volume_bs')} | Issue: {raw_case.get('issue_bs')}
Decision Date (BS): {raw_case.get('decision_date_bs')}
Meta: {raw_case.get('raw_meta_ne')}
Text:
{raw_case.get('full_text_ne', '')[:120000]}

=== TRANSLATED ENGLISH JSON ===
{json.dumps(en_compact, ensure_ascii=False, indent=2)}
"""
    raw_resp, used_model = _call_judge_llm(prompt, model_override=model_override)
    parsed = _extract_json(raw_resp)
    if isinstance(parsed, dict):
        parsed["_judge_model"] = used_model
    return parsed


def evaluate_case(
    page_id: int,
    *,
    deterministic_only: bool = False,
    model_override: str | None = None,
) -> dict[str, Any]:
    raw_path = RAW_JSON_DIR / f"nkp_{page_id}.json"
    en_path = EN_JSON_DIR / f"nkp_{page_id}_en.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw Nepali JSON: {raw_path}")
    if not en_path.exists():
        raise FileNotFoundError(f"Missing English JSON: {en_path}")

    raw_case = json.loads(raw_path.read_text(encoding="utf-8"))
    en_case = json.loads(en_path.read_text(encoding="utf-8"))

    det = run_deterministic_checks(raw_case, en_case)
    judge: dict[str, Any] | None = None
    if not deterministic_only:
        judge = run_llm_judge(raw_case, en_case, model_override=model_override)

    # Combine deterministic + LLM verdict strictly
    if det["critical_issues"]:
        final_verdict = "FAIL"
    elif judge:
        score = int(judge.get("overall_score_100") or 0)
        has_judge_critical = bool(judge.get("critical_errors"))
        if has_judge_critical or score < 70:
            final_verdict = "FAIL"
        elif score < 85 or det["warnings"]:
            final_verdict = "REVIEW"
        else:
            final_verdict = "PASS"
    else:
        final_verdict = "REVIEW" if det["warnings"] else "PASS"

    report = {
        "nkp_page_id": page_id,
        "decision_no": en_case.get("decision_no", ""),
        "case_title": en_case.get("case_title", ""),
        "source_url": en_case.get("source_url", ""),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "final_verdict": final_verdict,
        "overall_score_100": judge.get("overall_score_100") if judge else None,
        "deterministic": det,
        "llm_judge": judge,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"nkp_{page_id}_eval.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _discover_translated_ids() -> list[int]:
    if not EN_JSON_DIR.exists():
        return []
    ids: list[int] = []
    for p in sorted(EN_JSON_DIR.glob("nkp_*_en.json")):
        m = re.match(r"nkp_(\d+)_en\.json$", p.name)
        if m:
            ids.append(int(m.group(1)))
    return sorted(ids, reverse=True)


def _discover_raw_only_ids() -> list[int]:
    if not RAW_JSON_DIR.exists():
        return []
    en_ids = set(_discover_translated_ids())
    raw_only: list[int] = []
    for p in sorted(RAW_JSON_DIR.glob("nkp_*.json")):
        m = re.match(r"nkp_(\d+)\.json$", p.name)
        if m:
            pid = int(m.group(1))
            if pid not in en_ids:
                raw_only.append(pid)
    return sorted(raw_only, reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Legal English translation accuracy of scraped NKP judgments."
    )
    target = parser.add_mutually_exclusive_group(required=False)
    target.add_argument("--all", action="store_true", help="Evaluate all translated files in output/english_json/ (default)")
    target.add_argument("--ids", type=int, nargs="+", help="Specific NKP page IDs to evaluate")
    parser.add_argument(
        "--deterministic-only",
        action="store_true",
        help="Run fast deterministic checks only (zero LLM API calls)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip cases that already have a completed evaluation report (re-runs det-only reports when LLM judge is enabled)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of cases to evaluate in this run",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional OpenRouter judge model override (default: openai/gpt-4o-mini)",
    )
    args = parser.parse_args()

    page_ids = list(dict.fromkeys(args.ids)) if args.ids else _discover_translated_ids()
    raw_only_ids = _discover_raw_only_ids()
    if not page_ids:
        print("No translated NKP files found in case-scrape/output/english_json/.")
        if raw_only_ids:
            print(f"Found {len(raw_only_ids)} raw Nepali case(s) not yet translated.")
        return 1

    if args.limit is not None and args.limit > 0:
        page_ids = page_ids[: args.limit]

    reports: list[dict[str, Any]] = []
    print(f"Evaluating {len(page_ids)} translated case(s) (untranslated raw-only in output/: {len(raw_only_ids)})...\n")

    for idx, pid in enumerate(page_ids, start=1):
        existing_path = EVAL_DIR / f"nkp_{pid}_eval.json"
        if args.skip_existing and existing_path.exists():
            try:
                existing = json.loads(existing_path.read_text(encoding="utf-8"))
                if args.deterministic_only or existing.get("overall_score_100") is not None:
                    reports.append(existing)
                    print(f"[{idx}/{len(page_ids)}] Skipped NKP ID {pid} (cached: {existing.get('final_verdict')} {existing.get('overall_score_100')}/100)")
                    continue
            except (json.JSONDecodeError, OSError):
                pass

        print(f"[{idx}/{len(page_ids)}] Auditing NKP ID {pid}...")
        try:
            rep = evaluate_case(
                pid,
                deterministic_only=args.deterministic_only,
                model_override=args.model,
            )
            reports.append(rep)
            score_str = f"{rep['overall_score_100']}/100" if rep["overall_score_100"] is not None else "det-only"
            print(f"  -> {rep['final_verdict']} ({score_str}) | NKP {rep['decision_no']} — {rep['case_title']}")
            for err in rep["deterministic"]["critical_issues"]:
                print(f"     [CRITICAL] {err}")
            for warn in rep["deterministic"]["warnings"]:
                print(f"     [WARN]     {warn}")
            if rep["llm_judge"]:
                for err in rep["llm_judge"].get("critical_errors") or []:
                    print(f"     [JUDGE CRITICAL] {err}")
                summary = rep["llm_judge"].get("auditor_summary")
                if summary:
                    print(f"     [SUMMARY]  {summary}")
        except Exception as exc:
            print(f"  [ERROR] Could not evaluate {pid}: {exc}")

    # Save overall summary
    scores = [r["overall_score_100"] for r in reports if isinstance(r.get("overall_score_100"), (int, float))]
    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_evaluated": len(reports),
        "untranslated_raw_only": len(raw_only_ids),
        "passed": sum(1 for r in reports if r["final_verdict"] == "PASS"),
        "review": sum(1 for r in reports if r["final_verdict"] == "REVIEW"),
        "failed": sum(1 for r in reports if r["final_verdict"] == "FAIL"),
        "average_score_100": round(sum(scores) / len(scores), 1) if scores else None,
        "cases": [
            {
                "nkp_page_id": r["nkp_page_id"],
                "decision_no": r["decision_no"],
                "case_title": r["case_title"],
                "final_verdict": r["final_verdict"],
                "overall_score_100": r["overall_score_100"],
                "report_path": f"output/eval_reports/nkp_{r['nkp_page_id']}_eval.json",
            }
            for r in reports
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 64)
    print(
        f"SUMMARY: {summary['passed']} PASS | {summary['review']} REVIEW | "
        f"{summary['failed']} FAIL | Avg Score: {summary['average_score_100']}"
    )
    print(f"Full report saved -> {SUMMARY_PATH}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
