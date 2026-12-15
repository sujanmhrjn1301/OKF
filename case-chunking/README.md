# Supreme Court (NKP) Case Chunking, Ingestion & Parallel Retrieval Architecture

This folder implements the end-to-end pipeline for turning translated **Nepal Kanoon Patrika (NKP)** Supreme Court judgments (`case-scrape/output/english_json/nkp_*_en.json`) into searchable legal precedents connected directly to Nepal's statutes inside Supabase.

---

## 1. Why Statutes-First + Parallel Precedent Retrieval (Not Case-First)

In Nepal's statutory legal system, searching **cases first** and pulling statutes from them breaks down in live production for two reasons:
1. **Coverage gap:** Statutes cover every foundational provision (`2,112` chunks across 9 Acts), whereas scraped Supreme Court cases (`87` cases, `306` chunks) cover a subset of real-world disputes. For queries without a matching case, a case-first pipeline returns nothing or pulls unrelated statutes via weak matches.
2. **Repealed-law drift:** Older Supreme Court judgments frequently cite repealed laws (e.g., *Muluki Ain, 2020 BS* or *Interim Constitution, 2063 BS*). Anchoring retrieval on current statutes ensures governing rules are always up to date, while real cases provide authoritative judicial interpretation on top.

To avoid sequential latency, **Statute Search** and **Precedent Search** run **in parallel** using a **single shared batched embedding call**:

```text
User Query
   │
   ├─► [1] Intent Classification + Sub-Query Decomposition
   │
   ├─► [2] Single Batched OpenRouter Embedding Request (all sub-queries in 1 HTTP call)
   │
   ├─► [3] Parallel PostgreSQL Hybrid Search (ThreadPoolExecutor)
   │       ├── Branch A: Statutes (knowledge.hybrid_search_documents, doc_category != 'precedent')
   │       │             + Exact Section/Article Injection + Statutory Citation Graph
   │       └── Branch B: Real Cases (knowledge.hybrid_search_documents, filter_doc_category = 'precedent')
   │                     with relevance floor (filters out unrelated cases)
   │
   ├─► [4] Statute → Case Citation Graph Boost (~2 ms SQL lookup)
   │       Links top retrieved statutory (document_id, unit_number) pairs via
   │       knowledge.citation_edges (relation_type = 'interprets_provision')
   │       to Supreme Court cases that explicitly interpreted those provisions.
   │
   └─► [5] Two-Part Prompt Assembly & Generation
           ├── PART 1: Retrieved Laws & Statutes (inline in-text Article/Section citations)
           └── PART 2: Related Real-World Supreme Court Cases (blockquote callout cards;
                       omitted cleanly when no relevant case exists)
```

**Why this is fast in production:**
- PostgreSQL does **not** scan the whole table: FTS uses a **GIN inverted index** (`idx_chunks_fts`), vector search uses an **HNSW proximity graph** (`idx_chunks_embedding_hnsw`), and citation edges use **B-tree indexes**.
- Follow-up turns in an active conversation reuse `RetrievalCache` (`0` DB queries).
- Combining all sub-query embeddings into **1 batched HTTP request** and running statute + case DB searches in parallel hides case retrieval latency (~10 ms) behind statutory retrieval (~15 ms).

---

## 2. Storage Design: Unified `knowledge` Schema (`doc_category = 'precedent'`)

Cases are stored alongside statutes in `knowledge.documents` and `knowledge.document_chunks` with `doc_category = 'precedent'`:
- **Foreign-key integrity:** `knowledge.citation_edges` connects `nkp_<decision_no>` → target statute (`constitution`, `national_penal_code`, `criminal_procedure`, `electronic_transaction_act`, `banking_offence_and_punishment_act`, etc.) using `relation_type = 'interprets_provision'`.
- **Zero duplicated search infrastructure:** Reuses the existing `fts_tokens` trigger, GIN index, HNSW index, and `knowledge.hybrid_search_documents()` RPC.
- **Logical isolation at retrieval time:** Statutory retrieval excludes `precedent` rows, and precedent retrieval filters specifically to `filter_doc_category = 'precedent'`, so cases never crowd out statutory provisions.

---

## 3. Semantic Case Chunking Strategy (`chunk_cases.py`)

Each case JSON is chunked by **legal semantic section** rather than blind fixed-width windows:
1. **`ratio_decidendi`** — Binding legal principles (*Siddhanta*); highest priority during precedent ranking.
2. **`facts_and_issues`** — Material facts summary + legal issues framed by the Court.
3. **`reasoning_and_holding`** — Court's reasoning, final holding, and directive orders.

**Quality & sizing rules:**
- Target cap: `3,600` chars per chunk (hard ceiling `4,800` chars).
- Long sections split cleanly at **paragraph breaks (`\n\n`)** first (sentence boundaries as fallback), labeled `(Part k/n)`.
- Every chunk carries a compact (~548 char) English header (`Case`, `Citation`, `Court & Bench`, `Decision Date (BS)`, `Subject`, concise `Statutes Cited`), while full structured metadata is preserved in JSONB `metadata`.
- Old constitutions (*Interim Constitution 2063*, *Kingdom Constitution 2047*) are excluded from 2015 Constitution citation edges to prevent false article mapping.

---

## 4. Commands

```powershell
# 1. Local chunking & quality gate (no DB writes; writes output/chunked_cases.jsonl & chunk_report.json)
python case-chunking/chunk_cases.py

# 2. Dry-run ingestion check
python case-chunking/ingest_cases.py --dry-run

# 3. Idempotent ingestion into Supabase (skips already-ingested cases)
python case-chunking/ingest_cases.py

# 4. Backfill any NULL embeddings on precedent chunks
python case-chunking/ingest_cases.py --backfill-embeddings

# 5. Run chunker unit tests
python -m pytest tests/test_case_chunker.py -v
```
