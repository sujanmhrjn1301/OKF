"""
ingest_all_knowledge.py -- Idempotent 9-Document Knowledge Base Ingestion & Verification

Ensures ALL 9 legal documents in the repository are ingested into Supabase:
  1. constitution                       (from data/okf/constitution/ + article_graph.json)
  2. criminal_procedure                 (from data/okf/criminal_procedure/ + act_graph.json)
  3. national_penal_code                (from data/raw_pdf/national_penal_code.pdf)
  4. electronic_transaction_act         (from data/raw_pdf/electronic_transaction_act.pdf)
  5. e_commerce_act                     (from data/raw_pdf/e-commerce_act.pdf)
  6. privacy_act                        (from data/raw_pdf/privacy_act.pdf)
  7. right_to_information               (from data/raw_pdf/right_to_information.pdf)
  8. narcotic_drugs_control_act_2033    (from data/raw_pdf/narcotic_drugs_control_act_2033.pdf)
  9. banking_offence_and_punishment_act (from data/raw_pdf/banking_offence_and_punishment_act.pdf)

Usage:
  python ingest_all_knowledge.py
  python ingest_all_knowledge.py --backfill-embeddings
  python ingest_all_knowledge.py --force
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(Path(__file__).with_name(".env"))

from db_schema import SQL_SCHEMA_SETUP, get_db_connection
from document_uploader import (
    detect_document_type,
    embed_chunks,
    extract_legal_citation_edges,
    parse_act_document,
)
from setup_hybrid_search import HYBRID_SETUP_SQL
import vectorize

BASE_DIR = Path(__file__).resolve().parent

RAW_ACT_PDFS: list[Path] = [
    BASE_DIR / "data" / "raw_pdf" / "national_penal_code.pdf",
    BASE_DIR / "data" / "raw_pdf" / "electronic_transaction_act.pdf",
    BASE_DIR / "data" / "raw_pdf" / "e-commerce_act.pdf",
    BASE_DIR / "data" / "raw_pdf" / "privacy_act.pdf",
    BASE_DIR / "data" / "raw_pdf" / "right_to_information.pdf",
    BASE_DIR / "data" / "raw_pdf" / "narcotic_drugs_control_act_2033.pdf",
    BASE_DIR / "data" / "raw_pdf" / "banking_offence_and_punishment_act.pdf",
]


def upload_graph_edges(
    conn,
    graph: dict,
    source_doc: str = "constitution",
    target_doc: str = "constitution",
) -> int:
    """Insert provision-to-provision graph edges into knowledge.citation_edges."""
    rows = []
    doc_titles = {
        "constitution": "The Constitution of Nepal, 2015",
        "criminal_procedure": "The National Criminal Procedure (Code) Act, 2017",
    }

    for src_str, targets in graph.items():
        try:
            src_num = int(src_str)
        except ValueError:
            continue

        if isinstance(targets, list):
            for tgt_num in targets:
                rows.append((source_doc, src_num, target_doc, int(tgt_num), "refers_to", "{}"))
            continue

        source_title = doc_titles.get(source_doc, source_doc)
        detail = {
            k: v
            for k, v in targets.items()
            if k not in ("articles", "sections", "constitution_articles")
        }

        same_doc_key = "articles" if source_doc == "constitution" else "sections"
        for tgt_num in targets.get(same_doc_key, []):
            rel = "refers_to_article" if same_doc_key == "articles" else "refers_to_section"
            if source_doc == "constitution":
                pinpoints = [c for c in targets.get("article_clauses", []) if c.startswith(f"{tgt_num}(")]
            else:
                pinpoints = [s for s in targets.get("section_subsections", []) if s.startswith(f"{tgt_num}(")]

            unit_label = "Article" if source_doc == "constitution" else "Section"
            pinpoint_str = f" ({pinpoints[0]})" if pinpoints else ""
            edge_meta = {
                "scope": "INTRA_DOCUMENT",
                "source_document_title": source_title,
                "target_document_title": source_title,
                "relationship_label": f"{unit_label} {src_num} -> {unit_label} {tgt_num}{pinpoint_str} (Within Same Document)",
                "relationship_description": f"{unit_label} {src_num} refers internally within {source_title} to {unit_label} {tgt_num}{pinpoint_str}",
                "pinpoint": pinpoints,
            }
            for k, v in detail.items():
                if k not in edge_meta:
                    edge_meta[k] = v
            rows.append((source_doc, src_num, target_doc, int(tgt_num), rel, json.dumps(edge_meta)))

        for tgt_num in targets.get("constitution_articles", []):
            target_title = doc_titles["constitution"]
            const_pinpoints = [
                c for c in targets.get("constitution_article_clauses", []) if c.startswith(f"{tgt_num}(")
            ]
            pinpoint_str = f" ({const_pinpoints[0]})" if const_pinpoints else ""
            edge_meta = {
                "scope": "CROSS_DOCUMENT",
                "source_document_title": source_title,
                "target_document_title": target_title,
                "relationship_label": f"Section {src_num} ({source_title}) -> Article {tgt_num}{pinpoint_str} ({target_title}) [Cross-Act Citation]",
                "relationship_description": f"Section {src_num} of {source_title} refers across legislation to Article {tgt_num}{pinpoint_str} of {target_title}",
                "pinpoint": const_pinpoints,
            }
            for k, v in detail.items():
                if k not in edge_meta:
                    edge_meta[k] = v
            rows.append(
                (source_doc, src_num, "constitution", int(tgt_num), "cites_constitutional_article", json.dumps(edge_meta))
            )

    if not rows:
        return 0

    sql = """
    INSERT INTO knowledge.citation_edges (
        source_document_id, source_unit_number,
        target_document_id, target_unit_number,
        relation_type, metadata
    ) VALUES %s
    ON CONFLICT (source_document_id, source_unit_number, target_document_id, target_unit_number)
    DO UPDATE SET relation_type = EXCLUDED.relation_type, metadata = EXCLUDED.metadata;
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur, sql, rows, template="(%s, %s, %s, %s, %s, %s::jsonb)", page_size=100
        )
    conn.commit()
    print(f"[EDGES] Processed {len(rows)} edges for {source_doc}.")
    return len(rows)


def ensure_schema_and_fts(conn) -> None:
    """Non-destructively ensure all tables, columns, FTS triggers, and hybrid search RPCs exist."""
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(SQL_SCHEMA_SETUP)
        cur.execute(HYBRID_SETUP_SQL)
    print("[SCHEMA] Non-destructive schema, FTS triggers, GIN indexes, and hybrid search RPCs verified.")


def _doc_chunk_counts(conn, doc_id: str) -> tuple[bool, int, int]:
    """Return (doc_exists, registered_total_chunks, actual_chunk_count)."""
    with conn.cursor() as cur:
        cur.execute("SELECT total_chunks FROM knowledge.documents WHERE id = %s;", (doc_id,))
        row = cur.fetchone()
        if not row:
            return False, 0, 0
        registered = int(row[0] or 0)
        cur.execute("SELECT COUNT(*) FROM knowledge.document_chunks WHERE document_id = %s;", (doc_id,))
        actual = int(cur.fetchone()[0])
        return True, registered, actual


def ensure_okf_documents(conn, force: bool = False) -> None:
    """Ensure constitution and criminal_procedure OKF bundles and citation graphs are present."""
    for src_id in ("constitution", "criminal_procedure"):
        exists, reg_cnt, act_cnt = _doc_chunk_counts(conn, src_id)
        if not force and exists and act_cnt > 0 and reg_cnt == act_cnt:
            print(f"[SKIP] '{src_id}' already ingested ({act_cnt} chunks preserved).")
        else:
            print(f"[INGEST] Running OKF ingestion for '{src_id}'...")
            vectorize.ingest(src_id)

    # Ensure OKF citation graph edges are synced
    const_graph_path = BASE_DIR / "data" / "okf" / "constitution" / "article_graph.json"
    if const_graph_path.exists():
        with open(const_graph_path, "r", encoding="utf-8") as f:
            upload_graph_edges(conn, json.load(f), source_doc="constitution", target_doc="constitution")

    crim_graph_path = BASE_DIR / "data" / "okf" / "criminal_procedure" / "act_graph.json"
    if crim_graph_path.exists():
        with open(crim_graph_path, "r", encoding="utf-8") as f:
            upload_graph_edges(conn, json.load(f), source_doc="criminal_procedure", target_doc="criminal_procedure")


def ingest_pdf_act(conn, pdf_path: Path, force: bool = False) -> None:
    """Idempotently parse and ingest an Act/Code PDF into knowledge.documents, document_chunks, and citation_edges."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Repository PDF missing: {pdf_path}")

    profile = detect_document_type(pdf_path)
    chunks = parse_act_document(pdf_path, profile)
    if not chunks:
        raise ValueError(f"Parsed 0 chunks from {pdf_path.name}")

    edges = extract_legal_citation_edges(chunks, profile)
    exists, reg_cnt, act_cnt = _doc_chunk_counts(conn, profile.doc_id)

    if not force and exists and act_cnt == len(chunks) and reg_cnt == len(chunks):
        print(f"[SKIP] '{profile.doc_id}' already ingested ({act_cnt} chunks).")
    else:
        print(f"\n[INGEST] '{profile.doc_id}' ({profile.title}) -> {len(chunks)} chunks, {len(edges)} edges...")
        chunk_texts = [f"{c.title}\n\n{c.content}" for c in chunks]
        embeddings = embed_chunks(chunk_texts)

        rel_file_path = f"data/raw_pdf/{pdf_path.name}"
        doc_meta = {
            "source_pdf": rel_file_path,
            "total_pages": profile.total_pages,
            "detected_markers": profile.detected_markers,
        }

        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                # Replace document cleanly (cascades chunks & edges for this doc_id)
                cur.execute("DELETE FROM knowledge.documents WHERE id = %s;", (profile.doc_id,))
                cur.execute(
                    """
                    INSERT INTO knowledge.documents (
                        id, title, short_title, doc_category, status,
                        year_bs, year_ad, act_number, jurisdiction, language,
                        total_units, total_chunks, tags, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        profile.doc_id,
                        profile.title,
                        profile.short_title,
                        profile.doc_category,
                        "active",
                        profile.year_bs,
                        profile.year_ad,
                        profile.act_number,
                        profile.jurisdiction,
                        profile.language,
                        len(chunks),
                        len(chunks),
                        profile.tags,
                        json.dumps(doc_meta),
                    ),
                )

                insert_chunk_sql = """
                    INSERT INTO knowledge.document_chunks (
                        document_id, file_path, chunk_index, doc_type,
                        structural_ref, unit_number, parent_number, parent_title,
                        title, description, content, page,
                        clause_count, sub_clause_count, proviso_count, tags,
                        metadata, embedding
                    ) VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s
                    );
                """
                chunk_rows = []
                for c, emb in zip(chunks, embeddings):
                    chunk_rows.append((
                        profile.doc_id,
                        rel_file_path,
                        c.chunk_index,
                        c.doc_type,
                        c.structural_ref,
                        c.unit_number,
                        c.parent_number,
                        c.parent_title,
                        c.title,
                        f"{profile.short_title} - {c.structural_ref}",
                        c.content,
                        c.page,
                        c.clause_count,
                        c.sub_clause_count,
                        c.proviso_count,
                        profile.tags,
                        json.dumps(c.metadata),
                        str(emb) if emb is not None else None,
                    ))
                psycopg2.extras.execute_batch(cur, insert_chunk_sql, chunk_rows, page_size=100)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.autocommit = True

    # Upsert citation edges idempotently
    if edges:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM knowledge.documents;")
            valid_doc_ids = {r[0] for r in cur.fetchall()}

            edge_rows = []
            for e in edges:
                tgt_doc = e["target_document_id"]
                if tgt_doc not in valid_doc_ids:
                    continue
                edge_rows.append((
                    profile.doc_id,
                    int(e["source_unit_number"]),
                    tgt_doc,
                    int(e["target_unit_number"]),
                    e.get("relation_type", "refers_to_section"),
                    json.dumps(e.get("metadata", {})),
                ))

            if edge_rows:
                sql_edges = """
                    INSERT INTO knowledge.citation_edges (
                        source_document_id, source_unit_number,
                        target_document_id, target_unit_number,
                        relation_type, metadata
                    ) VALUES %s
                    ON CONFLICT (source_document_id, source_unit_number, target_document_id, target_unit_number)
                    DO UPDATE SET relation_type = EXCLUDED.relation_type, metadata = EXCLUDED.metadata;
                """
                psycopg2.extras.execute_values(
                    cur, sql_edges, edge_rows, template="(%s, %s, %s, %s, %s, %s::jsonb)", page_size=100
                )
        print(f"[EDGES] Synced {len(edge_rows)} citation edges for '{profile.doc_id}'.")


def backfill_missing_embeddings(conn, batch_size: int = 40) -> int:
    """Compute and commit embeddings incrementally for any knowledge.document_chunks rows where embedding IS NULL."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, title, content
            FROM knowledge.document_chunks
            WHERE embedding IS NULL
            ORDER BY id;
            """
        )
        missing_rows = cur.fetchall()

    if not missing_rows:
        print("[BACKFILL] All knowledge.document_chunks already have embeddings.")
        return 0

    total = len(missing_rows)
    print(f"[BACKFILL] Embedding {total} chunks in incremental batches of {batch_size}...")
    updated_total = 0

    for start in range(0, total, batch_size):
        batch = missing_rows[start : start + batch_size]
        texts = [f"{title}\n\n{content}" for _, title, content in batch]
        embeddings = embed_chunks(texts, batch_size=batch_size)

        updates = [
            (str(emb), row_id)
            for (row_id, _, _), emb in zip(batch, embeddings)
            if emb is not None
        ]
        if not updates:
            print(f"[BACKFILL] Batch {start + 1}-{start + len(batch)} unavailable; stopping early (committed {updated_total}/{total}).")
            break

        with conn.cursor() as cur:
            psycopg2.extras.execute_batch(
                cur,
                "UPDATE knowledge.document_chunks SET embedding = %s::vector WHERE id = %s;",
                updates,
                page_size=100,
            )
        updated_total += len(updates)
        print(f"[BACKFILL] Committed {updated_total}/{total} chunk embeddings.")

    return updated_total


def verify_knowledge_base(conn) -> dict[str, Any]:
    """Assert 9 documents, matching chunk counts, 100% FTS coverage, citation edges, and email_otps.failed_attempts."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                d.id,
                d.doc_category,
                d.total_chunks,
                COUNT(c.id) AS actual_chunks,
                COUNT(c.fts_tokens) AS fts_chunks,
                COUNT(c.embedding) AS embedded_chunks
            FROM knowledge.documents d
            LEFT JOIN knowledge.document_chunks c ON d.id = c.document_id
            WHERE d.doc_category != 'precedent'
            GROUP BY d.id, d.doc_category, d.total_chunks
            ORDER BY d.id;
            """
        )
        doc_rows = cur.fetchall()

        cur.execute(
            """
            SELECT source_document_id, COUNT(*)
            FROM knowledge.citation_edges
            GROUP BY source_document_id
            ORDER BY source_document_id;
            """
        )
        edge_counts = dict(cur.fetchall())

        cur.execute(
            """
            SELECT COUNT(*) FROM information_schema.columns
            WHERE table_schema = 'app_users' AND table_name = 'email_otps' AND column_name = 'failed_attempts';
            """
        )
        has_failed_attempts = cur.fetchone()[0] == 1

    print("\n" + "=" * 78)
    print("  KNOWLEDGE REPOSITORY VERIFICATION SUMMARY")
    print("=" * 78)
    print(f"{'Document ID':<34} {'Cat':<13} {'Chunks':>7} {'FTS':>7} {'Embeds':>7} {'Edges':>7}")
    print("-" * 78)

    total_chunks = 0
    total_fts = 0
    total_embeds = 0
    total_edges = 0

    for doc_id, cat, reg_cnt, act_cnt, fts_cnt, emb_cnt in doc_rows:
        e_cnt = edge_counts.get(doc_id, 0)
        print(f"{doc_id:<34} {cat:<13} {act_cnt:>7} {fts_cnt:>7} {emb_cnt:>7} {e_cnt:>7}")
        assert act_cnt > 0, f"{doc_id} has 0 chunks!"
        assert reg_cnt == act_cnt, f"{doc_id} total_chunks mismatch ({reg_cnt} vs {act_cnt})!"
        assert fts_cnt == act_cnt, f"{doc_id} missing fts_tokens ({fts_cnt} vs {act_cnt})!"
        assert e_cnt > 0, f"{doc_id} has 0 citation_edges!"
        total_chunks += act_cnt
        total_fts += fts_cnt
        total_embeds += emb_cnt
        total_edges += e_cnt

    print("-" * 78)
    print(f"{'TOTAL (' + str(len(doc_rows)) + ' documents)':<48} {total_chunks:>7} {total_fts:>7} {total_embeds:>7} {total_edges:>7}")
    print(f"app_users.email_otps.failed_attempts exists: {has_failed_attempts}")
    print("=" * 78)

    assert len(doc_rows) == 9, f"Expected 9 distinct knowledge.documents, got {len(doc_rows)}"
    assert total_fts == total_chunks, f"Expected 100% FTS coverage, got {total_fts}/{total_chunks}"
    assert has_failed_attempts, "Missing app_users.email_otps.failed_attempts column!"

    return {
        "document_count": len(doc_rows),
        "total_chunks": total_chunks,
        "total_fts": total_fts,
        "total_embeddings": total_embeds,
        "total_edges": total_edges,
        "has_failed_attempts": has_failed_attempts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Idempotently ingest all 9 legal documents into Supabase.")
    parser.add_argument("--force", action="store_true", help="Re-ingest all 7 raw PDFs even if already present")
    parser.add_argument("--backfill-embeddings", action="store_true", help="Backfill missing 1536-dim embeddings")
    args = parser.parse_args()

    conn = get_db_connection()
    try:
        ensure_schema_and_fts(conn)
        ensure_okf_documents(conn, force=args.force)
        for pdf_path in RAW_ACT_PDFS:
            ingest_pdf_act(conn, pdf_path, force=args.force)
        if args.backfill_embeddings:
            backfill_missing_embeddings(conn)
        verify_knowledge_base(conn)
        print("\n[SUCCESS] All 9 legal documents verified in Supabase!")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
