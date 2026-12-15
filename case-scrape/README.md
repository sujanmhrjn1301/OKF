# NKP Case Scraper (`nkp_scraper.py`)

Local-only Nepal Kanoon Patrika (`https://nkp.gov.np`) scraper, Legal English translator (with automatic victim/minor privacy anonymization), and PDF generator.

> **Gitignored:** `case-scrape/` is listed in `.gitignore`, so nothing inside this folder (scraped JSONs, PDFs, or `.env`) will ever be pushed to GitHub.

---

## Quick Start (Run from Repo Root)

Open PowerShell in `d:\Websites\Lexi Nepal [Antigravity]` and run any of the commands below:

### 1. Scrape + Translate to Legal English + Generate English & Nepali PDFs
```powershell
# Specific NKP page IDs (from https://nkp.gov.np/full_detail/<ID>)
python case-scrape/nkp_scraper.py --ids 10612 10613 --translate --pdf --raw-pdf
```

### 2. Scrape the "Most Viewed Precedents" (`धेरै हेरिएका नजिरहरु`) from `nkp.gov.np`
```powershell
python case-scrape/nkp_scraper.py --most-viewed --pdf --raw-pdf
```

### 3. Auto-discover and process the latest N cases from `nkp.gov.np`
```powershell
python case-scrape/nkp_scraper.py --latest 5 --translate --pdf --raw-pdf
```

### 3. Scrape a range of IDs (with polite delay)
```powershell
python case-scrape/nkp_scraper.py --start 10610 --end 10616 --delay 2.0 --translate --pdf --raw-pdf
```

### 4. Scrape raw Nepali JSON only (free, zero LLM calls)
```powershell
python case-scrape/nkp_scraper.py --latest 10
```

### 5. Re-render PDFs from already-cached JSON (zero extra LLM cost)
```powershell
python case-scrape/nkp_scraper.py --ids 10616 --pdf --raw-pdf
```

### 6. Force re-scrape & re-translate an already-cached case (e.g., to re-apply anonymization)
```powershell
python case-scrape/nkp_scraper.py --ids 10616 --pdf --raw-pdf --overwrite
```

---

## All CLI Options

| Flag | Description |
|---|---|
| `--ids <id ...>` | One or more specific NKP `full_detail/<id>` numbers |
| `--latest <N>` | Auto-discover and process the latest `N` decisions from the NKP homepage |
| `--start <id> --end <id>` | Process an inclusive range of NKP IDs |
| `--delay <seconds>` | Delay between HTTP requests to `nkp.gov.np` (default: `1.5`) |
| `--translate` | Translate Nepali judgment to structured `lexi_case_v1` Legal English JSON |
| `--pdf` | Generate clean, table-free English PDFs (automatically enables `--translate`) |
| `--raw-pdf` | Generate original Devanagari (Nepali) PDFs using Windows `Nirmala.ttf` |
| `--overwrite` | Re-scrape and re-translate even if cached JSON files already exist |

---

## API Key Configuration
- **Option A (Recommended):** Add `GEMINI_API_KEY=...` to `case-scrape/.env` (defaults to `gemini-2.5-flash`; override with `GEMINI_TRANSLATE_MODEL`).
- **Option B (Automatic fallback):** If `GEMINI_API_KEY` is not set, it automatically uses `OPENROUTER_API_KEY` from `backend/.env` (override model with `NKP_TRANSLATE_MODEL`).

---

## Output Structure
- `case-scrape/output/raw_json/nkp_<id>.json` — verbatim scraped Nepali metadata & paragraphs
- `case-scrape/output/raw_pdfs/NKP_<decision>_ne_id<id>.pdf` — original Nepali (Devanagari) PDF
- `case-scrape/output/english_json/nkp_<id>_en.json` — structured `lexi_case_v1` JSON (auto-categorized, victim/minor PII anonymized, pre-built `chunks` for RAG)
- `case-scrape/output/pdfs/NKP_<decision>_<subject>_id<id>.pdf` — clean, chunk-friendly English PDF
- `case-scrape/output/index.json` — summary catalog of all scraped cases
- `case-scrape/output/eval_reports/nkp_<id>_eval.json` — detailed accuracy audit per case
- `case-scrape/output/eval_summary.json` — overall accuracy scorecard

---

## Evaluate Translation Accuracy (`evaluate_translation.py`)

```powershell
# Full audit (deterministic checks + independent Legal Judge LLM rubric) on all translated cases:
python case-scrape/evaluate_translation.py --all

# Audit specific cases with a stronger judge model:
python case-scrape/evaluate_translation.py --ids 10612 10616 --model google/gemini-2.5-pro

# Fast deterministic-only checks (zero LLM calls):
python case-scrape/evaluate_translation.py --all --deterministic-only
```

---

## Download Most-Viewed Cases Across All 15 Legal Domains (`domain_downloader.py`)

```powershell
# 1. List all 15 Nepal legal domains:
python case-scrape/domain_downloader.py --list-domains

# 2. Preview top 7 most-viewed cases per domain (FREE — zero LLM calls):
python case-scrape/domain_downloader.py --per-domain 7 --discover-only

# 3. Download, translate (2-agent pipeline), and generate English + Nepali PDFs for specific domains:
python case-scrape/domain_downloader.py --domains banking_finance_and_aml criminal_and_narcotics --per-domain 7 --pdf --raw-pdf

# 4. Run all 15 domains (up to 7 most-viewed cases each):
python case-scrape/domain_downloader.py --per-domain 7 --pdf --raw-pdf
```
