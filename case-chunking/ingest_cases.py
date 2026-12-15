"""
ingest_cases.py -- Idempotent Supreme Court (NKP) Case Law Ingestion into Supabase

Reads chunked NKP Supreme Court cases (via chunk_cases.py) and ingests them into
the existing two-tier knowledge schema:
  - knowledge.documents       (doc_category = 'precedent', id = 'nkp_<decision_no>')
  - knowledge.document_chunks (FTS trigger populates fts_tokens + 1536-dim embeddings)
  - knowledge.citation_edges  (PRECEDENT_TO_STATUTE edges linking cases -> statutes)

Usage:
    python case-chunking/ingest_cases.py --dry-run
    python case-chunking/ingest_cases.py
    python case-chunking/ingest_cases.py --force
    python case-chunking/ingest_cases.py --backfill-embeddings
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import psycopg2.extras
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
CASE_CHUNKING_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(CASE_CHUNKING_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_CHUNKING_DIR))

load_dotenv(ROOT_DIR / ".env")

from chunk_cases import (
    DEFAULT_INPUT_DIR,
    MAX_CASE_CHUNK_CHARS,
    CaseChunk,
    CaseDocumentProfile,
    extract_case_statute_edges,
    parse_case_json,
)
from db_schema import SQL_SCHEMA_SETUP, get_db_connection
from setup_hybrid_search import HYBRID_SETUP_SQL
from vectorize import embed_chunks


def ensure_schema_ready(conn) -> None:
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(SQL_SCHEMA_SETUP)
        cur.execute(HYBRID_SETUP_SQL)
    print("[SCHEMA] Verified knowledge schema, FTS triggers, and hybrid search RPCs.")


def get_existing_document_ids(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM knowledge.documents;")
        return {str(row[0]) for row in cur.fetchall()}


def _case_chunk_counts(conn, doc_id: str) -> tuple[bool, int, int]:
    with conn.cursor() as cur:
        cur.execute("SELECT total_chunks FROM knowledge.documents WHERE id = %s;", (doc_id,))
        row = cur.fetchone()
        if not row:
            return False, 0, 0
        registered = int(row[0] or 0)
        cur.execute("SELECT COUNT(*) FROM knowledge.document_chunks WHERE document_id = %s;", (doc_id,))
        actual = int(cur.fetchone()[0])
        return True, registered, actual


def ingest_single_case(
    conn,
    profile: CaseDocumentProfile,
    chunks: list[CaseChunk],
    edges: list[dict[str, Any]],
    force: bool = False,
) -> tuple[str, int, int]:
    """
    Idempotently ingest one Supreme Court case into knowledge.documents,
    knowledge.document_chunks, and knowledge.citation_edges.
    Returns (status: 'ingested'|'skipped', chunk_count, edge_count).
    """
    exists, reg_cnt, act_cnt = _case_chunk_counts(conn, profile.doc_id)
    if not force and exists and act_cnt == len(chunks) and reg_cnt == len(chunks):
        return "skipped", act_cnt, len(edges)

    embed_inputs = [f"{c.structural_ref}\n\n{c.content}" for c in chunks]
    embeddings = embed_chunks(embed_inputs)

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO knowledge.documents (
                    id, title, short_title, doc_category, status,
                    year_bs, year_ad, act_number, jurisdiction, language,
                    total_units, total_chunks, tags, metadata
                ) VALUES (%s, %s, %s, 'precedent', 'active', %s, %s, %s, 'Nepal', 'en', %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    title = EXCLUDED.title,
                    short_title = EXCLUDED.short_title,
                    doc_category = 'precedent',
                    year_bs = EXCLUDED.year_bs,
                    act_number = EXCLUDED.act_number,
                    total_units = EXCLUDED.total_units,
                    total_chunks = EXCLUDED.total_chunks,
                    tags = EXCLUDED.tags,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW();
                """,
                (
                    profile.doc_id,
                    profile.case_title,
                    profile.short_title,
                    profile.year_bs,
                    (profile.year_bs - 57) if profile.year_bs else None,
                    profile.case_number or profile.citation_label,
                    1,
                    len(chunks),
                    profile.tags,
                    json.dumps(
                        {
                            "decision_no": profile.decision_no,
                            "citation_label": profile.citation_label,
                            "court_and_bench": profile.court_and_bench,
                            "judges": profile.judges,
                            "decision_date_bs": profile.decision_date_bs,
                            "volume_bs": profile.volume_bs,
                            "issue_bs": profile.issue_bs,
                            "nkp_page_id": profile.nkp_page_id,
                            "source_url": profile.source_url,
                            "domain_id": profile.domain_id,
                            "procedural_posture": profile.procedural_posture,
                            "victim_privacy_redacted": profile.victim_privacy_redacted,
                            "subject": profile.subject,
                            "statutes_cited": profile.statutes_cited,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )

            cur.execute("DELETE FROM knowledge.document_chunks WHERE document_id = %s;", (profile.doc_id,))

            insert_chunk_sql = """
                INSERT INTO knowledge.document_chunks (
                    document_id, file_path, chunk_index, doc_type,
                    structural_ref, unit_number, parent_number, parent_title,
                    title, description, content, page,
                    clause_count, sub_clause_count, proviso_count,
                    tags, metadata, embedding
                ) VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    0, 0, 0,
                    %s, %s, %s
                );
            """
            rows = []
            for c, emb in zip(chunks, embeddings):
                rows.append(
                    (
                        c.document_id,
                        c.file_path,
                        c.chunk_index,
                        c.doc_type,
                        c.structural_ref,
                        c.unit_number,
                        c.parent_number,
                        c.parent_title,
                        c.title,
                        c.description,
                        c.content,
                        None,
                        c.tags,
                        json.dumps(c.metadata, ensure_ascii=False),
                        str(emb) if emb is not None else None,
                    )
                )
            psycopg2.extras.execute_batch(cur, insert_chunk_sql, rows, page_size=50)

            cur.execute("DELETE FROM knowledge.citation_edges WHERE source_document_id = %s;", (profile.doc_id,))
            if edges:
                edge_sql = """
                    INSERT INTO knowledge.citation_edges (
                        source_document_id, source_unit_number,
                        target_document_id, target_unit_number,
                        relation_type, metadata
                    ) VALUES %s
                    ON CONFLICT (source_document_id, source_unit_number, target_document_id, target_unit_number)
                    DO UPDATE SET relation_type = EXCLUDED.relation_type, metadata = EXCLUDED.metadata;
                """
                edge_rows = [
                    (
                        e["source_document_id"],
                        e["source_unit_number"],
                        e["target_document_id"],
                        e["target_unit_number"],
                        e["relation_type"],
                        json.dumps(e["metadata"], ensure_ascii=False),
                    )
                    for e in edges
                ]
                psycopg2.extras.execute_values(
                    cur, edge_sql, edge_rows, template="(%s, %s, %s, %s, %s, %s::jsonb)", page_size=50
                )

        conn.commit()
        return "ingested", len(chunks), len(edges)
    except Exception:
        conn.rollback()
        raise


def backfill_case_embeddings(conn, batch_size: int = 50) -> int:
    """Populate NULL embeddings on precedent chunks without modifying text or FTS tokens."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.structural_ref, c.content
            FROM knowledge.document_chunks c
            JOIN knowledge.documents d ON d.id = c.document_id
            WHERE d.doc_category = 'precedent' AND c.embedding IS NULL
            ORDER BY c.id;
            """
        )
        missing = cur.fetchall()

    if not missing:
        print("[BACKFILL] All precedent chunks already have embeddings.")
        return 0

    print(f"[BACKFILL] Found {len(missing)} precedent chunks with NULL embeddings...")
    texts = [f"{ref or ''}\n\n{content}" for _, ref, content in missing]
    embeddings = embed_chunks(texts, batch_size=batch_size)

    updates = [(str(emb), row_id) for (row_id, _, _), emb in zip(missing, embeddings) if emb is not None]
    if not updates:
        print("[BACKFILL] OpenRouter embeddings unavailable; 0 precedent rows updated.")
        return 0

    conn.autocommit = False
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            "UPDATE knowledge.document_chunks SET embedding = %s::vector WHERE id = %s;",
            updates,
            page_size=100,
        )
    conn.commit()
    print(f"[BACKFILL] Updated embeddings for {len(updates)} precedent chunks.")
    return len(updates)


def verify_precedents(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(DISTINCT d.id) AS total_cases,
                COUNT(c.id) AS total_chunks,
                COUNT(c.fts_tokens) AS fts_chunks,
                COUNT(c.embedding) AS embed_chunks
            FROM knowledge.documents d
            LEFT JOIN knowledge.document_chunks c ON c.document_id = d.id
            WHERE d.doc_category = 'precedent';
            """
        )
        total_cases, total_chunks, fts_chunks, embed_chunks_cnt = cur.fetchone()
        cur.execute(
            """
            SELECT COUNT(*) FROM knowledge.citation_edges
            WHERE relation_type = 'interprets_provision';
            """
        )
        total_edges = cur.fetchone()[0]

    print("\n" + "=" * 72)
    print("  SUPREME COURT PRECEDENT INGESTION VERIFICATION")
    print("=" * 72)
    print(f"Total Precedent Cases : {total_cases}")
    print(f"Total Case Chunks     : {total_chunks} (FTS: {fts_chunks}, Embeddings: {embed_chunks_cnt})")
    print(f"Case->Statute Edges   : {total_edges}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest chunked NKP Supreme Court cases into Supabase.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Directory with nkp_*_en.json files")
    parser.add_argument("--max-chars", type=int, default=MAX_CASE_CHUNK_CHARS, help="Max target chars per chunk")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if case already exists with matching chunk count")
    parser.add_argument("--backfill-embeddings", action="store_true", help="Backfill NULL embeddings on precedent chunks")
    parser.add_argument("--dry-run", action="store_true", help="Parse and report without writing to Supabase")
    args = parser.parse_args()

    json_files = sorted(args.input_dir.glob("nkp_*_en.json"))
    if not json_files:
        sys.exit(f"ERROR: No nkp_*_en.json files found in {args.input_dir}")

    parsed: list[tuple[CaseDocumentProfile, list[CaseChunk]]] = [
        parse_case_json(p, max_chunk_chars=args.max_chars) for p in json_files
    ]

    if args.dry_run:
        total_chunks = sum(len(chunks) for _, chunks in parsed)
        total_edges = sum(len(extract_case_statute_edges(prof)) for prof, _ in parsed)
        print(f"[DRY-RUN] {len(parsed)} cases -> {total_chunks} chunks, {total_edges} statute edges. No DB writes performed.")
        return

    conn = get_db_connection()
    try:
        ensure_schema_ready(conn)
        conn.autocommit = False
        known_doc_ids = get_existing_document_ids(conn)

        ingested = 0
        skipped = 0
        total_chunks = 0
        total_edges = 0
        for profile, chunks in parsed:
            edges = extract_case_statute_edges(profile, known_doc_ids=known_doc_ids)
            status, c_cnt, e_cnt = ingest_single_case(conn, profile, chunks, edges, force=args.force)
            if status == "ingested":
                ingested += 1
                print(f"[INGEST] {profile.doc_id} ({profile.citation_label}) -> {c_cnt} chunks, {e_cnt} edges")
            else:
                skipped += 1
            total_chunks += c_cnt
            total_edges += e_cnt

        print(f"\n[DONE] Ingested: {ingested} | Skipped: {skipped} | Chunks: {total_chunks} | Edges: {total_edges}")

        if args.backfill_embeddings:
            backfill_case_embeddings(conn)

        verify_precedents(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
