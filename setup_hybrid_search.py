"""
setup_hybrid_search.py -- Enable Full-Text Search (fts_tokens + GIN + Triggers)
and Reciprocal Rank Fusion (RRF) Hybrid Search in Supabase PostgreSQL.

Supports:
  - knowledge.document_chunks (Dense Vector when available + Sanitized AND/OR FTS + RRF)
  - user_vault.user_document_chunks (User-isolated Dense + Sanitized AND/OR FTS + RRF)
"""

from __future__ import annotations

from db_schema import SQL_SCHEMA_SETUP, get_db_connection


HYBRID_SETUP_SQL = """
-- 1. Sanitize query text into meaningful lexeme tokens (no bare plainto_tsquery AND-trap)
CREATE OR REPLACE FUNCTION knowledge.sanitize_fts_tokens(p_query TEXT)
RETURNS TEXT[]
LANGUAGE plpgsql
IMMUTABLE
SECURITY INVOKER
SET search_path = knowledge, user_vault, public, extensions
AS $$
DECLARE
    v_cleaned TEXT;
    v_raw_tokens TEXT[];
    v_tok TEXT;
    v_result TEXT[] := ARRAY[]::TEXT[];
    v_stop_fillers TEXT[] := ARRAY[
        'namaste', 'hello', 'hi', 'hey', 'please', 'help', 'worried', 'very',
        'much', 'about', 'what', 'when', 'where', 'which', 'who', 'whom',
        'whose', 'why', 'how', 'can', 'could', 'would', 'should', 'shall',
        'will', 'may', 'might', 'does', 'did', 'do', 'is', 'are', 'was',
        'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
        'the', 'and', 'for', 'with', 'that', 'this', 'these', 'those',
        'from', 'into', 'onto', 'upon', 'over', 'under', 'between', 'among',
        'through', 'during', 'before', 'after', 'above', 'below', 'not',
        'but', 'nor', 'yet', 'so', 'if', 'then', 'else', 'than', 'also',
        'just', 'only', 'even', 'still', 'really', 'actually', 'tell',
        'explain', 'know', 'want', 'need', 'someone', 'anyone', 'something',
        'anything', 'person', 'people', 'nepal', 'nepali', 'law', 'laws',
        'legal', 'act', 'section', 'article', 'according', 'provision', 'provisions'
    ];
BEGIN
    v_cleaned := regexp_replace(lower(COALESCE(p_query, '')), '[^a-z0-9]+', ' ', 'g');
    v_raw_tokens := regexp_split_to_array(trim(v_cleaned), '\\s+');

    IF v_raw_tokens IS NULL THEN
        RETURN v_result;
    END IF;

    FOREACH v_tok IN ARRAY v_raw_tokens LOOP
        IF v_tok IS NULL OR v_tok = '' THEN
            CONTINUE;
        END IF;
        IF length(v_tok) < 2 AND v_tok !~ '^[0-9]+$' THEN
            CONTINUE;
        END IF;
        IF v_tok = ANY(v_stop_fillers) THEN
            CONTINUE;
        END IF;
        IF numnode(to_tsquery('english', v_tok)) = 0 THEN
            CONTINUE;
        END IF;
        IF NOT (v_tok = ANY(v_result)) THEN
            v_result := array_append(v_result, v_tok);
        END IF;
        IF array_length(v_result, 1) >= 14 THEN
            EXIT;
        END IF;
    END LOOP;

    -- Fallback: if all tokens were domain fillers (e.g. "law section"), keep non-stopword tokens
    IF array_length(v_result, 1) IS NULL THEN
        FOREACH v_tok IN ARRAY v_raw_tokens LOOP
            IF v_tok IS NOT NULL AND length(v_tok) >= 2 AND numnode(to_tsquery('english', v_tok)) > 0 THEN
                IF NOT (v_tok = ANY(v_result)) THEN
                    v_result := array_append(v_result, v_tok);
                END IF;
                IF array_length(v_result, 1) >= 8 THEN
                    EXIT;
                END IF;
            END IF;
        END LOOP;
    END IF;

    RETURN v_result;
END;
$$;

-- 2. Backfill fts_tokens on existing knowledge.document_chunks & user_vault.user_document_chunks
UPDATE knowledge.document_chunks
SET fts_tokens =
    setweight(to_tsvector('english', COALESCE(structural_ref, '') || ' ' || COALESCE(title, '')), 'A') ||
    setweight(to_tsvector('english', COALESCE(parent_title, '') || ' ' || COALESCE(array_to_string(tags, ' '), '')), 'B') ||
    setweight(to_tsvector('english', COALESCE(description, '') || ' ' || COALESCE(content, '')), 'C')
WHERE fts_tokens IS NULL;

UPDATE user_vault.user_document_chunks
SET fts_tokens =
    setweight(to_tsvector('english', COALESCE(metadata->>'structural_ref', '') || ' ' || COALESCE(metadata->>'title', '')), 'A') ||
    setweight(to_tsvector('english', COALESCE(metadata->>'parent_title', '')), 'B') ||
    setweight(to_tsvector('english', COALESCE(content, '')), 'C')
WHERE fts_tokens IS NULL;

-- 3. Hybrid Search RPC for Global Knowledge Base (Dense + Sanitized AND/OR FTS + RRF)
DROP FUNCTION IF EXISTS knowledge.hybrid_search_documents(TEXT, VECTOR, INT, TEXT, TEXT, INT, INT);

CREATE OR REPLACE FUNCTION knowledge.hybrid_search_documents(
    query_text TEXT,
    query_embedding VECTOR(1536) DEFAULT NULL,
    match_count INT DEFAULT 15,
    filter_document_id TEXT DEFAULT NULL,
    filter_doc_category TEXT DEFAULT NULL,
    filter_unit_number INT DEFAULT NULL,
    rrf_k INT DEFAULT 60
)
RETURNS TABLE (
    id BIGINT,
    document_id TEXT,
    document_title TEXT,
    doc_category TEXT,
    structural_ref TEXT,
    unit_number INTEGER,
    parent_number INTEGER,
    parent_title TEXT,
    doc_type TEXT,
    title TEXT,
    content TEXT,
    file_path TEXT,
    page INTEGER,
    clause_count INTEGER,
    sub_clause_count INTEGER,
    proviso_count INTEGER,
    tags TEXT[],
    similarity FLOAT,
    fts_rank FLOAT,
    rrf_score FLOAT
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = knowledge, user_vault, public, extensions
AS $$
DECLARE
    v_tokens TEXT[];
    v_and_tsq TSQUERY := NULL;
    v_or_tsq TSQUERY := NULL;
BEGIN
    v_tokens := knowledge.sanitize_fts_tokens(query_text);
    IF array_length(v_tokens, 1) > 0 THEN
        v_and_tsq := to_tsquery('english', array_to_string(v_tokens, ' & '));
        v_or_tsq := to_tsquery('english', array_to_string(v_tokens, ' | '));
    END IF;

    RETURN QUERY
    WITH dense_search AS (
        SELECT
            c.id,
            (1 - (c.embedding <=> query_embedding))::FLOAT AS sim,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> query_embedding)::INT AS rank
        FROM knowledge.document_chunks c
        JOIN knowledge.documents d ON c.document_id = d.id
        WHERE
            query_embedding IS NOT NULL
            AND c.embedding IS NOT NULL
            AND (1 - (c.embedding <=> query_embedding)) > 0.18
            AND (filter_document_id IS NULL OR c.document_id = filter_document_id)
            AND (filter_doc_category IS NULL OR d.doc_category = filter_doc_category)
            AND (filter_unit_number IS NULL OR c.unit_number = filter_unit_number)
        ORDER BY c.embedding <=> query_embedding
        LIMIT match_count * 3
    ),
    sparse_scored AS (
        SELECT
            c.id,
            (
                CASE WHEN v_and_tsq IS NOT NULL AND c.fts_tokens @@ v_and_tsq THEN 1.0 ELSE 0.0 END
                + CASE WHEN v_or_tsq IS NOT NULL THEN ts_rank_cd('{0.1, 0.2, 0.4, 1.0}', c.fts_tokens, v_or_tsq, 32)::FLOAT ELSE 0.0 END
                + CASE WHEN filter_unit_number IS NOT NULL AND c.unit_number = filter_unit_number THEN 0.75 ELSE 0.0 END
            )::FLOAT AS fts_score
        FROM knowledge.document_chunks c
        JOIN knowledge.documents d ON c.document_id = d.id
        WHERE
            (filter_document_id IS NULL OR c.document_id = filter_document_id)
            AND (filter_doc_category IS NULL OR d.doc_category = filter_doc_category)
            AND (filter_unit_number IS NULL OR c.unit_number = filter_unit_number)
            AND (
                (v_or_tsq IS NOT NULL AND c.fts_tokens @@ v_or_tsq)
                OR (filter_unit_number IS NOT NULL AND c.unit_number = filter_unit_number)
            )
    ),
    sparse_search AS (
        SELECT
            s.id,
            s.fts_score,
            ROW_NUMBER() OVER (ORDER BY s.fts_score DESC, s.id ASC)::INT AS rank
        FROM sparse_scored s
        ORDER BY s.fts_score DESC, s.id ASC
        LIMIT match_count * 3
    ),
    combined AS (
        SELECT
            COALESCE(d.id, s.id) AS chunk_id,
            COALESCE(d.sim, 0.0)::FLOAT AS sim,
            COALESCE(s.fts_score, 0.0)::FLOAT AS f_score,
            (
                COALESCE(1.0 / (rrf_k + d.rank), 0.0)
                + COALESCE(1.0 / (rrf_k + s.rank), 0.0)
                + CASE WHEN filter_unit_number IS NOT NULL THEN 0.02 ELSE 0.0 END
            )::FLOAT AS score
        FROM dense_search d
        FULL OUTER JOIN sparse_search s ON d.id = s.id
    )
    SELECT
        c.id,
        c.document_id,
        doc.title AS document_title,
        doc.doc_category,
        c.structural_ref,
        c.unit_number,
        c.parent_number,
        c.parent_title,
        c.doc_type,
        c.title,
        c.content,
        c.file_path,
        c.page,
        c.clause_count,
        c.sub_clause_count,
        c.proviso_count,
        c.tags,
        comb.sim AS similarity,
        comb.f_score AS fts_rank,
        comb.score AS rrf_score
    FROM combined comb
    JOIN knowledge.document_chunks c ON comb.chunk_id = c.id
    JOIN knowledge.documents doc ON c.document_id = doc.id
    ORDER BY comb.score DESC, c.id ASC
    LIMIT match_count;
END;
$$;

-- 4. Hybrid Search RPC for User Vault (User-Isolated Dense + Sanitized AND/OR FTS + RRF)
DROP FUNCTION IF EXISTS user_vault.hybrid_search_user_documents(UUID, TEXT, VECTOR, UUID, INT, INT);

CREATE OR REPLACE FUNCTION user_vault.hybrid_search_user_documents(
    p_user_id UUID,
    p_query_text TEXT,
    p_query_embedding VECTOR(1536) DEFAULT NULL,
    p_document_id UUID DEFAULT NULL,
    p_match_count INT DEFAULT 15,
    p_rrf_k INT DEFAULT 60
)
RETURNS TABLE (
    id BIGINT,
    document_id UUID,
    chunk_index INTEGER,
    page_number INTEGER,
    content TEXT,
    metadata JSONB,
    similarity FLOAT,
    fts_rank FLOAT,
    rrf_score FLOAT
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = knowledge, user_vault, public, extensions
AS $$
DECLARE
    v_tokens TEXT[];
    v_and_tsq TSQUERY := NULL;
    v_or_tsq TSQUERY := NULL;
BEGIN
    v_tokens := knowledge.sanitize_fts_tokens(p_query_text);
    IF array_length(v_tokens, 1) > 0 THEN
        v_and_tsq := to_tsquery('english', array_to_string(v_tokens, ' & '));
        v_or_tsq := to_tsquery('english', array_to_string(v_tokens, ' | '));
    END IF;

    RETURN QUERY
    WITH dense_search AS (
        SELECT
            c.id,
            (1 - (c.embedding <=> p_query_embedding))::FLOAT AS sim,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> p_query_embedding)::INT AS rank
        FROM user_vault.user_document_chunks c
        WHERE
            c.user_id = p_user_id
            AND (p_document_id IS NULL OR c.document_id = p_document_id)
            AND p_query_embedding IS NOT NULL
            AND c.embedding IS NOT NULL
            AND (1 - (c.embedding <=> p_query_embedding)) > 0.18
        ORDER BY c.embedding <=> p_query_embedding
        LIMIT p_match_count * 3
    ),
    sparse_scored AS (
        SELECT
            c.id,
            (
                CASE WHEN v_and_tsq IS NOT NULL AND c.fts_tokens @@ v_and_tsq THEN 1.0 ELSE 0.0 END
                + CASE WHEN v_or_tsq IS NOT NULL THEN ts_rank_cd('{0.1, 0.2, 0.4, 1.0}', c.fts_tokens, v_or_tsq, 32)::FLOAT ELSE 0.0 END
            )::FLOAT AS fts_score
        FROM user_vault.user_document_chunks c
        WHERE
            c.user_id = p_user_id
            AND (p_document_id IS NULL OR c.document_id = p_document_id)
            AND v_or_tsq IS NOT NULL
            AND c.fts_tokens @@ v_or_tsq
    ),
    sparse_search AS (
        SELECT
            s.id,
            s.fts_score,
            ROW_NUMBER() OVER (ORDER BY s.fts_score DESC, s.id ASC)::INT AS rank
        FROM sparse_scored s
        ORDER BY s.fts_score DESC, s.id ASC
        LIMIT p_match_count * 3
    ),
    combined AS (
        SELECT
            COALESCE(d.id, s.id) AS chunk_id,
            COALESCE(d.sim, 0.0)::FLOAT AS sim,
            COALESCE(s.fts_score, 0.0)::FLOAT AS f_score,
            (
                COALESCE(1.0 / (p_rrf_k + d.rank), 0.0)
                + COALESCE(1.0 / (p_rrf_k + s.rank), 0.0)
            )::FLOAT AS score
        FROM dense_search d
        FULL OUTER JOIN sparse_search s ON d.id = s.id
    )
    SELECT
        c.id,
        c.document_id,
        c.chunk_index,
        c.page_number,
        c.content,
        c.metadata,
        comb.sim AS similarity,
        comb.f_score AS fts_rank,
        comb.score AS rrf_score
    FROM combined comb
    JOIN user_vault.user_document_chunks c ON comb.chunk_id = c.id
    ORDER BY comb.score DESC, c.id ASC
    LIMIT p_match_count;
END;
$$;
"""


def setup_hybrid():
    print("=" * 60)
    print("  Setting up PostgreSQL Hybrid Search (Dense + FTS + RRF)")
    print("=" * 60)
    conn = get_db_connection()
    conn.autocommit = True
    cur = conn.cursor()

    try:
        cur.execute(SQL_SCHEMA_SETUP)
        cur.execute(HYBRID_SETUP_SQL)
        print("[SUCCESS] Schema, FTS Triggers, GIN Indexes & Hybrid RRF Functions Active!")
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    setup_hybrid()
