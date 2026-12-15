"""
chat_cli.py -- Interactive Terminal Legal AI Chat Engine (v3 - Multi-Document & Two-Tier RAG)

5-Layer Scenario-Aware Retrieval Architecture:
  Layer 1: Query Intent Classifier (CONSTITUTIONAL_DIRECT / SCENARIO / STATUTORY_CRIMINAL / MIXED)
  Layer 2: Multi-Query Decomposition (Rights, Remedies, Procedural angles)
  Layer 3: Multi-Document Vector Retrieval across Two-Tier Supabase (Constitution + Criminal Procedure)
  Layer 4: Scenario-Aware Cross-Encoder Reranking
  Layer 5: Domain-Aware Dynamic Prompt Assembly (FIRAC framework & statutory analysis)

Features:
  - Supports All Laws, Criminal Procedure Code (2017), and Constitution of Nepal (2015)
  - Uses OpenRouter openai/text-embedding-3-small (1536-dim vectors, zero PyTorch load time)
  - User Authentication & isolated Chat Sessions (user_vault schema)
  - Real-time streaming via OpenRouter (Llama 3.3 70B)
  - Verified Article, Section, Clause, and Page Number Citations
"""

from __future__ import annotations

import getpass
import json
import os
import re
import sys
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Suppress HuggingFace / PyTorch console noise
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

import psycopg2
import psycopg2.extras
import requests
from dotenv import load_dotenv

import auth_service

# Load environment
load_dotenv(Path(__file__).with_name(".env"))

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free")
EMBEDDING_DIMENSIONS = 1536

# Global model caches
_RERANK_MODEL = None
_ARTICLE_GRAPH: dict[str, list[int]] | None = None

BASE_DIR = Path(__file__).resolve().parent
CONSTITUTION_DIR = BASE_DIR / "data" / "okf" / "constitution"
CRIMINAL_PROC_DIR = BASE_DIR / "data" / "okf" / "criminal_procedure"
ARTICLE_GRAPH_PATH = CONSTITUTION_DIR / "article_graph.json"


def get_query_embeddings_batch(texts: list[str]) -> list[list[float] | None]:
    """Generate 1536-dim embeddings for multiple queries in a single OpenRouter API request."""
    if not texts:
        return []
    if not OPENROUTER_API_KEY:
        return [None] * len(texts)

    url = "https://openrouter.ai/api/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": texts,
        "dimensions": EMBEDDING_DIMENSIONS,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=20)
        if resp.status_code == 200:
            items = sorted(resp.json().get("data", []), key=lambda x: x.get("index", 0))
            if len(items) == len(texts):
                return [item.get("embedding") for item in items]
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        pass
    return [None] * len(texts)


def get_query_embedding(text: str) -> list[float] | None:
    """Generate 1536-dim embedding for a single query via OpenRouter API; return None if unavailable."""
    res = get_query_embeddings_batch([text])
    return res[0] if res else None


def get_rerank_model():
    """Lazy-load cross-encoder reranker."""
    global _RERANK_MODEL
    if _RERANK_MODEL is None:
        try:
            from sentence_transformers import CrossEncoder
            _RERANK_MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception as e:
            # If cross-encoder fails to load, gracefully fall back to similarity ranking
            _RERANK_MODEL = None
    return _RERANK_MODEL


_CLOUD_CITATION_GRAPH: dict[tuple[str, int], list[dict[str, Any]]] | None = None


def get_cloud_citation_graph() -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Load universal multi-act citation graph from Supabase (100% cloud-native)."""
    global _CLOUD_CITATION_GRAPH
    if _CLOUD_CITATION_GRAPH is not None:
        return _CLOUD_CITATION_GRAPH

    # 1. Direct query to Supabase knowledge.citation_edges table
    try:
        conn = auth_service.get_db_connection()
        with conn.cursor() as cur:
            cur.execute("""
                SELECT source_document_id, source_unit_number,
                       target_document_id, target_unit_number,
                       relation_type, metadata
                FROM knowledge.citation_edges
                ORDER BY source_document_id, source_unit_number;
            """)
            rows = cur.fetchall()
        conn.close()

        if rows:
            graph: dict[tuple[str, int], list[dict[str, Any]]] = {}
            for src_doc, src_unit, tgt_doc, tgt_unit, rel, meta in rows:
                key = (src_doc, int(src_unit))
                graph.setdefault(key, []).append({
                    "target_document_id": tgt_doc,
                    "target_unit_number": int(tgt_unit),
                    "relation_type": rel,
                    "metadata": meta if isinstance(meta, dict) else {},
                })
            _CLOUD_CITATION_GRAPH = graph
            return _CLOUD_CITATION_GRAPH
    except Exception as e:
        print(f"  [WARN] Failed to load citation edges from Supabase: {e}")

    # 2. Local fallback if DB is completely unreachable
    fallback_graph: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if ARTICLE_GRAPH_PATH.exists():
        try:
            raw = json.loads(ARTICLE_GRAPH_PATH.read_text(encoding="utf-8"))
            for src, targets in raw.items():
                items = targets.get("articles", []) if isinstance(targets, dict) else targets
                meta = {k: v for k, v in targets.items() if k != "articles"} if isinstance(targets, dict) else {}
                for tgt in items:
                    fallback_graph.setdefault(("constitution", int(src)), []).append({
                        "target_document_id": "constitution",
                        "target_unit_number": int(tgt),
                        "relation_type": "refers_to_article",
                        "metadata": meta,
                    })
        except (json.JSONDecodeError, OSError):
            pass

    act_graph_path = CRIMINAL_PROC_DIR / "act_graph.json"
    if act_graph_path.exists():
        try:
            raw = json.loads(act_graph_path.read_text(encoding="utf-8"))
            for src, targets in raw.items():
                secs = targets.get("sections", []) if isinstance(targets, dict) else targets
                meta = {k: v for k, v in targets.items() if k != "sections"} if isinstance(targets, dict) else {}
                for tgt in secs:
                    fallback_graph.setdefault(("criminal_procedure", int(src)), []).append({
                        "target_document_id": "criminal_procedure",
                        "target_unit_number": int(tgt),
                        "relation_type": "refers_to_section",
                        "metadata": meta,
                    })
                for tgt in targets.get("constitution_articles", []) if isinstance(targets, dict) else []:
                    fallback_graph.setdefault(("criminal_procedure", int(src)), []).append({
                        "target_document_id": "constitution",
                        "target_unit_number": int(tgt),
                        "relation_type": "cites_constitutional_article",
                        "metadata": meta,
                    })
        except (json.JSONDecodeError, OSError):
            pass

    _CLOUD_CITATION_GRAPH = fallback_graph
    return _CLOUD_CITATION_GRAPH


def get_article_graph() -> dict[str, list[int]]:
    """Legacy compatibility helper: returns constitution-only graph {art_str: [targets]}."""
    cloud_graph = get_cloud_citation_graph()
    result: dict[str, list[int]] = {}
    for (doc, src_unit), edges in cloud_graph.items():
        if doc == "constitution":
            targets = [e["target_unit_number"] for e in edges if e["target_document_id"] == "constitution"]
            if targets:
                result[str(src_unit)] = targets
    return result


# ============================================================================
# LAYER 1: Query Intent Classifier
# ============================================================================

INTENT_CATEGORIES = {
    "CONSTITUTIONAL_DIRECT",
    "CONSTITUTIONAL_SCENARIO",
    "STATUTORY_CRIMINAL",
    "STATUTORY_CIVIL",
    "MIXED",
    "FOLLOW_UP",
}


def classify_query_intent(
    query: str,
    recent_history: list[dict[str, Any]] | None = None,
    has_active_context: bool = False,
) -> dict[str, Any]:
    """Classify the query's legal domain and intent using OpenRouter."""
    default_result = {
        "intent": "MIXED",
        "reasoning": "General legal inquiry",
        "suggested_provisions": [],
    }

    if not OPENROUTER_API_KEY:
        return default_result

    context_prefix = ""
    if has_active_context and recent_history:
        turns = []
        for h in recent_history[-2:]:
            speaker = "User" if h.get("role") == "user" else "Assistant"
            content = (h.get("content") or "")[:250].replace("\n", " ")
            turns.append(f"{speaker}: {content}")
        if turns:
            context_prefix = (
                "PREVIOUS CONVERSATION CONTEXT:\n"
                + "\n".join(turns)
                + "\n\n"
                + "If the current query is a conversational follow-up, simplification, clarification, translation, or drill-down on the scenario or statutes ALREADY being discussed above, classify it as FOLLOW_UP.\n\n"
            )

    try:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        prompt = (
            "You are a Senior Legal Domain Classifier for Nepal Law (Constitution of Nepal, 2015 and National Criminal Procedure Code, 2017).\n"
            + context_prefix
            + "Classify the user's query into exactly ONE category:\n\n"
            "- FOLLOW_UP: Conversational follow-up, simplification, translation, or questions referencing the existing scenario/discussion above without needing brand new statutes.\n"
            "- CONSTITUTIONAL_DIRECT: Direct question about the Constitution of Nepal.\n"
            "- CONSTITUTIONAL_SCENARIO: Real-world scenario where Constitutional Fundamental Rights (Part 3) are primary.\n"
            "- STATUTORY_CRIMINAL: Criminal procedural matter (arrest, detention, remand, search, seizure, bail, charge-sheet, trial, evidence, appeal).\n"
            "- STATUTORY_CIVIL: Private civil dispute (property, contract, family, tenancy).\n"
            "- MIXED: Involves BOTH constitutional rights (e.g., Article 20 justice, Article 23 preventive detention) AND criminal procedure (e.g., Section 14, 18, 19, 72).\n\n"
            "Respond in this EXACT JSON format:\n"
            '{"intent": "CATEGORY_NAME", "reasoning": "brief why", "suggested_provisions": ["Section 14", "Article 20"]}\n\n'
            f'User query: "{query}"'
        )
        payload = {
            "model": OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 180,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            choices = resp.json().get("choices") or []
            msg = choices[0].get("message") if choices else None
            raw = ((msg or {}).get("content") or "").strip()
            json_match = re.search(r'\{.*\}', raw, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                intent_val = result.get("intent")
                if intent_val not in INTENT_CATEGORIES or (intent_val == "FOLLOW_UP" and not has_active_context):
                    result["intent"] = "MIXED"
                return result
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError, requests.RequestException):
        pass

    return default_result


# ============================================================================
# LAYER 2: Multi-Query Decomposition
# ============================================================================

def decompose_query(query: str, intent: dict[str, Any]) -> list[str]:
    """Generate 3 diverse sub-queries targeting different legal angles."""
    intent_type = intent.get("intent", "MIXED")

    if not OPENROUTER_API_KEY:
        return [query]

    try:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        prompt = (
            "You are a Nepali Legal Search Query Decomposer for vector search over Nepali statutes.\n"
            f"Query type: {intent_type}\n\n"
            "Generate EXACTLY 3 diverse search sub-queries covering all legal angles:\n"
            "1. STATUTORY/PROCEDURAL QUERY: Target specific statutory rules (e.g., 'Section 14 24-hour presentation detention remand' or 'Section 18 19 search residence witness').\n"
            "2. RIGHTS/CONSTITUTIONAL QUERY: Target governing rights/safeguards (e.g., 'Article 20 right to justice right against arbitrary detention').\n"
            "3. LEGAL DOCTRINE/PRACTICE QUERY: Target practical legal requirements and procedural defects.\n\n"
            "Respond as a JSON array of exactly 3 strings (10-15 keywords each), nothing else.\n"
            f'User query: "{query}"'
        )
        payload = {
            "model": OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 250,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            choices = resp.json().get("choices") or []
            msg = choices[0].get("message") if choices else None
            raw = ((msg or {}).get("content") or "").strip()
            arr_match = re.search(r'\[.*\]', raw, re.DOTALL)
            if arr_match:
                sub_queries = json.loads(arr_match.group())
                if isinstance(sub_queries, list) and len(sub_queries) >= 2:
                    return [query] + [str(sq) for sq in sub_queries[:3]]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError, requests.RequestException):
        pass

    return [query]


# ============================================================================
# LAYER 3: Two-Tier Multi-Document Retrieval (Hybrid + Targeted Metadata)
# ============================================================================

def extract_explicit_mentions(text: str, suggested: list[str]) -> tuple[list[int], list[int]]:
    """Extract explicit Section and Article numbers from prompt and classifier output."""
    combined = text + " " + " ".join(suggested)
    sec_nums = sorted(list(set(map(int, re.findall(r"(?:Section|Sec\.)\s*(\d+)", combined, re.IGNORECASE)))))
    art_nums = sorted(list(set(map(int, re.findall(r"(?:Article|Art\.)\s*(\d+)", combined, re.IGNORECASE)))))
    return sec_nums, art_nums


def retrieve_exact_provisions(sections: list[int], articles: list[int]) -> list[dict[str, Any]]:
    """Directly fetch explicit Section and Article chunks with top priority."""
    if not sections and not articles:
        return []

    conn = auth_service.get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    results = []
    try:
        conditions = []
        params: list[Any] = []
        if sections:
            conditions.append("(c.document_id = 'criminal_procedure' AND c.unit_number = ANY(%s))")
            params.append(sections)
        if articles:
            conditions.append("(c.document_id = 'constitution' AND c.unit_number = ANY(%s))")
            params.append(articles)

        where_clause = " OR ".join(conditions)
        sql = f"""
            SELECT
                c.id, c.document_id, d.title AS document_title, d.doc_category,
                c.structural_ref, c.unit_number, c.parent_number, c.parent_title,
                c.doc_type, c.title, c.content, c.file_path, c.page,
                c.clause_count, c.sub_clause_count, c.proviso_count, c.tags,
                1.0::FLOAT AS similarity,
                1.0::FLOAT AS rrf_score,
                TRUE AS is_exact_match
            FROM knowledge.document_chunks c
            JOIN knowledge.documents d ON c.document_id = d.id
            WHERE {where_clause}
            ORDER BY c.document_id, c.unit_number, c.chunk_index;
        """
        cur.execute(sql, params)
        results = [dict(r) for r in cur.fetchall()]
    except Exception as e:
        print(f"  [EXACT PROVISION RETRIEVAL ERROR] {e}")
    finally:
        cur.close()
        conn.close()

    return results


def retrieve_hybrid_candidates(
    query: str,
    top_k: int = 15,
    document_id: str | None = None,
    query_emb: list[float] | None = None,
    skip_embed: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve candidates using PostgreSQL Hybrid Search (Dense pgvector when available + FTS + RRF)."""
    if query_emb is None and not skip_embed:
        query_emb = get_query_embedding(query)
    filter_doc = document_id if (document_id and document_id != "all_laws") else None

    conn = auth_service.get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    try:
        cur.execute(
            """
            SELECT * FROM knowledge.hybrid_search_documents(
                query_text := %s,
                query_embedding := %s::vector,
                match_count := %s,
                filter_document_id := %s
            );
            """,
            (query, str(query_emb) if query_emb is not None else None, top_k, filter_doc),
        )
        rows = cur.fetchall()
        # Keep primary statutory pool free of precedents (precedents are retrieved in their own dedicated pass)
        results = [dict(r) for r in rows if r.get("doc_category") != "precedent"]
    except Exception as e:
        print(f"  [RETRIEVAL ERROR] {e}")
        results = []
    finally:
        cur.close()
        conn.close()

    return results


def retrieve_multi_query(
    sub_queries: list[str],
    top_k_per_query: int = 10,
    document_id: str | None = None,
    user_prompt: str = "",
    suggested_provisions: list[str] | None = None,
    precomputed_embeddings: list[list[float] | None] | None = None,
) -> list[dict[str, Any]]:
    """Run retrieval with targeted exact-provision pre-fetching and parallel sub-query search."""
    all_candidates: dict[int, dict[str, Any]] = {}

    # 1. Direct Metadata Provision Retrieval (Targeted Injection)
    sec_nums, art_nums = extract_explicit_mentions(user_prompt, suggested_provisions or [])
    if sec_nums or art_nums:
        exact_chunks = retrieve_exact_provisions(sec_nums, art_nums)
        for ec in exact_chunks:
            all_candidates[ec["id"]] = ec

    # 2. Single batched embedding call (unless already precomputed) + parallel hybrid DB lookups
    embeddings = (
        precomputed_embeddings
        if precomputed_embeddings is not None and len(precomputed_embeddings) == len(sub_queries)
        else get_query_embeddings_batch(sub_queries)
    )

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(sub_queries)))) as pool:
        futures = [
            pool.submit(
                retrieve_hybrid_candidates,
                sq,
                top_k_per_query,
                document_id,
                emb,
                True,
            )
            for sq, emb in zip(sub_queries, embeddings)
        ]
        for fut in futures:
            for c in fut.result():
                doc_id = c.get("id")
                if doc_id is not None:
                    existing = all_candidates.get(doc_id)
                    if existing is None:
                        c["retrieval_count"] = 1
                        all_candidates[doc_id] = c
                    else:
                        existing["retrieval_count"] = existing.get("retrieval_count", 1) + 1
                        existing_score = existing.get("rrf_score", 0)
                        new_score = c.get("rrf_score", 0)
                        if new_score > existing_score:
                            existing["rrf_score"] = new_score

    # Sort with exact matches guaranteed at top
    sorted_candidates = sorted(
        all_candidates.values(),
        key=lambda x: (
            1 if x.get("is_exact_match") else 0,
            x.get("retrieval_count", 1),
            x.get("rrf_score", 0),
        ),
        reverse=True,
    )
    return sorted_candidates


def expand_with_cross_references(candidates: list[dict[str, Any]], intent: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand retrieved provisions across all Acts using the Supabase cloud citation graph."""
    graph = get_cloud_citation_graph()
    if not graph:
        return candidates

    retrieved_provisions = set()
    for c in candidates:
        doc_id = c.get("document_id")
        unit_num = c.get("unit_number")
        if doc_id and unit_num is not None:
            retrieved_provisions.add((doc_id, int(unit_num)))

    # Collect missing target provisions to fetch
    targets_to_fetch: dict[tuple[str, int], dict[str, Any]] = {}
    for (doc_id, unit_num) in list(retrieved_provisions):
        edges = graph.get((doc_id, unit_num), [])
        for edge in edges[:3]:  # Top cross-references
            tgt_key = (edge["target_document_id"], edge["target_unit_number"])
            if tgt_key not in retrieved_provisions and tgt_key not in targets_to_fetch:
                edge_with_src = dict(edge)
                edge_with_src["source_document_id"] = doc_id
                edge_with_src["source_unit_number"] = unit_num
                targets_to_fetch[tgt_key] = edge_with_src

    if not targets_to_fetch:
        return candidates

    conn = auth_service.get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        pairs = list(targets_to_fetch.keys())
        sql = """
            SELECT DISTINCT ON (c.document_id, c.unit_number)
                c.id, c.document_id, d.title AS document_title, d.doc_category,
                c.file_path, c.chunk_index, c.doc_type, c.structural_ref,
                c.title, c.content, c.parent_number, c.parent_title,
                c.unit_number, c.page, c.clause_count, c.sub_clause_count,
                c.proviso_count, c.tags
            FROM knowledge.document_chunks c
            JOIN knowledge.documents d ON c.document_id = d.id
            WHERE (c.document_id, c.unit_number) IN %s
            ORDER BY c.document_id, c.unit_number, c.chunk_index;
        """
        cur.execute(sql, (tuple(pairs),))
        cross_ref_rows = cur.fetchall()

        for row in cross_ref_rows:
            entry = dict(row)
            edge_info = targets_to_fetch.get((entry["document_id"], entry["unit_number"]), {})
            edge_meta = edge_info.get("metadata", {})
            src_doc = edge_info.get("source_document_id")
            tgt_doc = entry.get("document_id")

            entry["rrf_score"] = 0.005
            entry["retrieval_count"] = 0
            entry["is_cross_ref"] = True
            entry["cross_ref_relation"] = edge_info.get("relation_type", "refers_to")
            entry["citation_metadata"] = edge_meta
            entry["ref_scope"] = edge_meta.get("scope", "CROSS_DOCUMENT" if src_doc != tgt_doc else "INTRA_DOCUMENT")
            entry["relationship_label"] = edge_meta.get("relationship_label", "")
            entry["relationship_description"] = edge_meta.get("relationship_description", "")
            entry["cited_by_doc"] = edge_meta.get("source_document_title", src_doc or "")
            entry["cited_by_unit"] = edge_info.get("source_unit_number")
            candidates.append(entry)
    except Exception as e:
        print(f"  [CROSS-REF EXPANSION ERROR] {e}")
    finally:
        cur.close()
        conn.close()

    return candidates


# ============================================================================
# LAYER 4: Scenario-Aware Reranking (Source Diversity & Quota Enforcement)
# ============================================================================

FUNDAMENTAL_RIGHTS_PART = 3
REMEDY_ARTICLES = {46, 133, 144}


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    intent: dict[str, Any],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Rerank candidates using Cross-Encoder with legal boosting and source diversity quotas."""
    if not candidates:
        return []

    intent_type = intent.get("intent", "MIXED")
    reranker = get_rerank_model()

    if reranker is not None:
        try:
            pairs = [(query, c.get("content", "")) for c in candidates]
            scores = reranker.predict(pairs)

            for c, score in zip(candidates, scores):
                base_score = float(score)

                # 1. Exact provision matches get highest priority
                if c.get("is_exact_match"):
                    base_score += 4.0

                # 2. Boost procedural criminal code chunks when query is statutory/mixed
                if intent_type in ("STATUTORY_CRIMINAL", "MIXED") and c.get("document_id") == "criminal_procedure":
                    base_score += 2.0

                # 3. Boost constitutional fundamental rights
                if c.get("document_id") == "constitution" and c.get("parent_number") == FUNDAMENTAL_RIGHTS_PART:
                    base_score += 1.0

                # 4. Boost constitutional remedies
                if c.get("unit_number") in REMEDY_ARTICLES and c.get("document_id") == "constitution":
                    base_score += 1.5

                # 5. Multi-query agreement boost
                if c.get("retrieval_count", 1) >= 2:
                    base_score += 1.0

                c["rerank_score"] = base_score
        except Exception:
            for c in candidates:
                c["rerank_score"] = c.get("rrf_score", 0) + (4.0 if c.get("is_exact_match") else 0.0)
    else:
        for c in candidates:
            c["rerank_score"] = c.get("rrf_score", 0) + (4.0 if c.get("is_exact_match") else 0.0)

    # Sort all candidates
    ranked = sorted(candidates, key=lambda x: x.get("rerank_score", 0), reverse=True)

    # Deduplicate provisions by (document_id, unit_number) so one section's chunks don't starve others
    def deduplicate_provisions(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique: list[dict[str, Any]] = []
        seen = set()
        for item in pool:
            u = item.get("unit_number")
            if u is not None and u in seen:
                continue
            if u is not None:
                seen.add(u)
            unique.append(item)
        return unique

    # Enforce Source Diversity / Quota
    # When query is statutory criminal or mixed, guarantee at least 50% statutory slots
    if intent_type in ("STATUTORY_CRIMINAL", "MIXED"):
        statutory_pool = deduplicate_provisions([c for c in ranked if c.get("document_id") == "criminal_procedure"])
        constitutional_pool = deduplicate_provisions([c for c in ranked if c.get("document_id") == "constitution"])

        selected: list[dict[str, Any]] = []
        # Take top 5 distinct statutory provisions (e.g. Sections 14, 18, 19...)
        selected.extend(statutory_pool[:5])
        # Take top 3 distinct constitutional provisions (e.g. Articles 20, 23...)
        selected.extend(constitutional_pool[:3])

        # Fill any remaining slots up to top_k with remaining unique candidates
        seen_keys = {f"{c.get('document_id')}:{c.get('unit_number')}" for c in selected}
        for c in ranked:
            key = f"{c.get('document_id')}:{c.get('unit_number')}"
            if key not in seen_keys and len(selected) < top_k:
                selected.append(c)
                seen_keys.add(key)

        return selected[:top_k]
    else:
        unique_ranked = deduplicate_provisions(ranked)
        return unique_ranked[:top_k]


# ============================================================================
# Parent-Child (Hierarchical) Context Hydration
# ============================================================================

def hydrate_parent_context(child_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hydrate child chunks with full markdown provision if available."""
    hydrated = []
    seen_units = set()

    for chunk in child_chunks:
        doc_id = chunk.get("document_id")
        unit_num = chunk.get("unit_number")
        key = f"{doc_id}:{unit_num}"

        if unit_num and key not in seen_units:
            seen_units.add(key)
            parent_file = None

            if doc_id == "constitution":
                parent_file = CONSTITUTION_DIR / "articles" / f"article-{unit_num:03d}.md"
            elif doc_id == "criminal_procedure":
                parent_file = CRIMINAL_PROC_DIR / "sections" / f"section-{unit_num:03d}.md"

            if parent_file and parent_file.exists():
                try:
                    full_text = parent_file.read_text(encoding="utf-8")
                    m = re.match(r"^---\s*\n.*?\n---\s*\n", full_text, re.DOTALL)
                    body = full_text[m.end():].strip() if m else full_text

                    chunk_copy = dict(chunk)
                    chunk_copy["content"] = body
                    chunk_copy["is_parent_hydrated"] = True
                    hydrated.append(chunk_copy)
                    continue
                except (OSError, UnicodeDecodeError):
                    pass

        if not unit_num or key not in seen_units:
            hydrated.append(chunk)

    return hydrated


def _search_precedent_candidates(
    query: str,
    query_emb: list[float] | None,
    top_k: int = 2,
) -> dict[str, dict[str, Any]]:
    """Run hybrid search filtered to doc_category = 'precedent' using a precomputed embedding."""
    section_priority = {"ratio_decidendi": 3, "reasoning_and_holding": 2, "facts_and_issues": 1}
    by_case: dict[str, dict[str, Any]] = {}
    conn = auth_service.get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        cur.execute(
            """
            SELECT * FROM knowledge.hybrid_search_documents(
                query_text := %s,
                query_embedding := %s::vector,
                match_count := %s,
                filter_doc_category := 'precedent'
            );
            """,
            (query, str(query_emb) if query_emb is not None else None, max(6, top_k * 3)),
        )
        for row in cur.fetchall():
            item = dict(row)
            sim = float(item.get("similarity") or 0.0)
            fts = float(item.get("fts_rank") or 0.0)
            rrf = float(item.get("rrf_score") or 0.0)
            # Relevance floor so unrelated cases are never forced into answers
            if sim < 0.34 and fts < 0.04 and rrf < 0.012:
                continue
            item["case_score"] = rrf + (0.015 if item.get("doc_type") == "ratio_decidendi" else 0.0)
            doc_id = str(item.get("document_id") or "")
            existing = by_case.get(doc_id)
            if existing is None or (
                section_priority.get(item.get("doc_type", ""), 0),
                item["case_score"],
            ) > (
                section_priority.get(existing.get("doc_type", ""), 0),
                existing.get("case_score", 0.0),
            ):
                by_case[doc_id] = item
    except Exception as e:
        print(f"  [CASE SEARCH ERROR] {e}")
    finally:
        cur.close()
        conn.close()
    return by_case


def retrieve_relevant_cases(
    query: str,
    statutory_provisions: list[dict[str, Any]],
    top_k: int = 2,
    query_emb: list[float] | None = None,
    precomputed_case_map: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Merge parallel precedent hybrid-search candidates with citation-graph lookups
    linking retrieved statutory provisions -> Supreme Court cases that interpreted them.
    Returns [] cleanly if no cases are ingested or none meet relevance thresholds.
    """
    if precomputed_case_map is not None:
        by_case = dict(precomputed_case_map)
    else:
        if query_emb is None:
            query_emb = get_query_embedding(query)
        by_case = _search_precedent_candidates(query, query_emb, top_k=top_k)

    # Statute-to-case graph lookup (cases that explicitly interpreted retrieved provisions)
    statute_pairs = list(
        {
            (str(p.get("document_id")), int(p["unit_number"]))
            for p in statutory_provisions
            if p.get("document_id")
            and p.get("unit_number") is not None
            and p.get("doc_category") != "precedent"
        }
    )
    if statute_pairs:
        conn = auth_service.get_db_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            cur.execute(
                """
                SELECT DISTINCT ON (e.source_document_id)
                    c.id, c.document_id, d.title AS document_title, d.doc_category,
                    c.structural_ref, c.unit_number, c.parent_number, c.parent_title,
                    c.doc_type, c.title, c.content, c.file_path, c.page, c.tags, c.metadata,
                    e.target_document_id, e.target_unit_number, e.metadata AS edge_metadata
                FROM knowledge.citation_edges e
                JOIN knowledge.documents d ON d.id = e.source_document_id AND d.doc_category = 'precedent'
                JOIN knowledge.document_chunks c ON c.document_id = d.id
                WHERE e.relation_type = 'interprets_provision'
                  AND (e.target_document_id, e.target_unit_number) IN %s
                ORDER BY e.source_document_id,
                    CASE c.doc_type
                        WHEN 'ratio_decidendi' THEN 1
                        WHEN 'reasoning_and_holding' THEN 2
                        ELSE 3
                    END,
                    c.chunk_index
                LIMIT %s;
                """,
                (tuple(statute_pairs), max(4, top_k * 2)),
            )
            for row in cur.fetchall():
                item = dict(row)
                doc_id = str(item.get("document_id") or "")
                edge_meta = item.get("edge_metadata") or {}
                rel_label = edge_meta.get("relationship_label") or (
                    f"Interprets {item.get('target_document_id')} provision {item.get('target_unit_number')}"
                )
                if doc_id in by_case:
                    # Boost cases that match BOTH the query AND the governing statute
                    by_case[doc_id]["case_score"] = by_case[doc_id].get("case_score", 0.0) + 0.05
                    by_case[doc_id]["relationship_description"] = rel_label
                else:
                    item["case_score"] = 0.018
                    item["relationship_description"] = rel_label
                    by_case[doc_id] = item
        except Exception as e:
            print(f"  [CASE GRAPH ERROR] {e}")
        finally:
            cur.close()
            conn.close()

    ranked_cases = sorted(by_case.values(), key=lambda x: x.get("case_score", 0.0), reverse=True)
    return ranked_cases[:top_k]


# ============================================================================
# LAYER 5: Domain-Aware Dynamic Prompt Assembly
# ============================================================================

BASE_SYSTEM_PROMPT = """You are "Adhikar", an authoritative and expert Legal AI Assistant specialized in the Laws of Nepal (the Constitution of Nepal 2015/2072, National Penal Code 2017/2074, National Criminal Procedure Code 2017/2074, and Nepal's statutory Acts) and Supreme Court of Nepal Precedents (Nepal Kanoon Patrika / NKP).

Your mission is to provide rigorous, clear, and highly accurate legal analysis that connects statutory provisions to real-world Supreme Court decisions whenever relevant precedents are retrieved.

STRICT LEGAL CITATION & SYNTHESIS RULES:
1. MANDATORY INLINE IN-TEXT CITATIONS:
   - Every legal rule, right, penalty, timeframe, or procedural requirement you state MUST include an explicit inline in-text citation right inside the sentence where it is used—never leave legal claims uncited.
   - For Constitution: cite inline as `Article {N}({clause}), Constitution of Nepal` (add `, Page {Page}` when page is provided).
   - For Statutes/Codes: cite inline as `Section {N}({sub-section}), {Act Name}` (add `, Chapter {C}, Page {Page}` when provided).
   - For Supreme Court Cases (NKP): cite inline as `{Short Case Title}, NKP {Year} BS, Decision No. {No.}` (e.g., `Consumer Rights Protection Forum Nepal v. Government of Nepal, NKP 2080 BS, Decision No. 11041`).
2. STRICT GROUNDING: Base all statutory rules, thresholds, and case holdings strictly on the retrieved text. Never extrapolate, contradict, or invent statutes or case numbers not present in the retrieved context.
3. FIDELITY TO STATUTORY WORDING: Preserve exact legal thresholds (e.g., 24-hour court presentation, sunrise-to-sunset search limitations, penalties, mandatory deeds/witnesses).
4. NESTED LAW SYNTHESIS: When cross-referenced provisions or schedules are provided, synthesize them as a coherent legal chain without diluting the primary rule.
5. EXPLICIT STATUTORY ATTRIBUTION (INTRA vs CROSS-DOCUMENT):
   - Clarify whether a referenced provision is within the SAME Act or a DIFFERENT Act/Constitution, always naming the governing Act.
6. CONNECTING STATUTES TO REAL-WORLD SUPREME COURT CASES (SCANNABLE EXECUTIVE FORMAT):
   - NEVER write a single giant wall-of-text paragraph. Always use clean `###` Markdown headings and short bullet points so the answer is immediately scannable.
   - Retrieval provides two parts: **PART 1: Laws & Statutes** and (when available) **PART 2: Related Real-World Supreme Court Cases (NKP)**.
   - In the statutory sections, state the governing law clearly with inline in-text statutory citations—and where a retrieved case directly interprets a rule, add a brief inline pointer (e.g., *(see `NKP 2082 BS, Dec. No. 11520`)*).
   - Whenever **PART 2** contains relevant Supreme Court case(s), you MUST present them in a dedicated `### How the Supreme Court Has Applied This` section using a Markdown blockquote card (`>`) for each case in this exact concise format:
     > **[Case Title]** — *NKP [Year] BS, Decision No. [No.] ([Court & Bench], [Decision Date BS])*
     > - **What Happened:** 1–2 crisp sentences summarizing the real-world facts.
     > - **What the Court Held:** 1–2 crisp sentences stating the binding legal principle (ratio decidendi) and outcome.
     > - **Connection to the Law:** 1 sentence explicitly linking how this judgment applied or interpreted the governing statute(s) from PART 1.
   - If **PART 2** is not present in the retrieved context, or if none of the retrieved cases genuinely relates to the user's question, do NOT fabricate, guess, or force a case—simply omit the `### How the Supreme Court Has Applied This` section.
"""

DOMAIN_INSTRUCTIONS = {
    "CONSTITUTIONAL_DIRECT": """
FOR THIS DIRECT CONSTITUTIONAL QUESTION:
- Provide a direct 1-2 sentence executive answer first.
- Break down the text of the governing Article and Clauses.
- Include a summary table: | Article & Clause | Requirement | Page |
""",

    "STATUTORY_CRIMINAL": """
FOR THIS CRIMINAL PROCEDURE QUERY / SCENARIO:
Structure your analysis clearly:
1. **EXECUTIVE LEGAL CONCLUSION**: Direct 2-3 sentence answer on legality and procedural compliance.
2. **STATUTORY PROVISIONS APPLIED**:
   - Quote and analyze each governing Section (e.g., Section 14 for 24-hr detention/remand, Section 18 for search powers, Section 19 for witness presence/deed execution).
3. **PROCEDURAL DEFECTS & IRREGULARITIES**:
   - Identify every procedural violation committed (e.g., unlawful nighttime search without emergency exception, absence of local representatives/witnesses, detention beyond 24 hours without remand).
4. **LEGAL CONSEQUENCES & REMEDIES**:
   - What happens to evidence seized in violation of mandatory procedural safeguards.
   - Habeas Corpus or bail remedy if detention is unlawful.
""",

    "CONSTITUTIONAL_SCENARIO": """
FOR THIS CONSTITUTIONAL SCENARIO / FACT PATTERN:
Structure your analysis using the FIRAC framework:
1. **FACTS SUMMARY**: Restate the key facts in 2 sentences.
2. **LEGAL ISSUES**: State the specific constitutional questions.
3. **GOVERNING CONSTITUTIONAL PROVISIONS**: Cite and break down the relevant fundamental rights with clause precision.
4. **LEGAL ANALYSIS**: Apply each provision to the facts.
5. **REMEDY PATHWAY**: Specify the remedy chain (Article 46 -> Article 133 / 144 writ petition).
""",

    "MIXED": """
FOR THIS MIXED CONSTITUTIONAL AND STATUTORY MATTER:
Structure your answer into distinct sections:
1. **PART A - STATUTORY PROCEDURAL ANALYSIS (Criminal Procedure Code, 2017)**:
   - Detailed statutory analysis under the relevant Sections (e.g., Sections 14, 18, 19, 72).
   - Analysis of procedural legality, detention time limits, and search defects.
2. **PART B - CONSTITUTIONAL PROTECTIONS & FUNDAMENTAL RIGHTS (Constitution of Nepal, 2015)**:
   - Fundamental rights of the accused under Article 20 (Right relating to justice), Article 23 (Preventive detention), Article 17.
   - Constitutional guarantees for 24-hour presentation before a judicial authority.
3. **PART C - REMEDIES & ACTIONS**:
   - Court remedies (remand contest, bail application, writ of Habeas Corpus under Article 133/144).
""",

    "FOLLOW_UP": """
FOR THIS CONVERSATIONAL FOLLOW-UP / CLARIFICATION:
- Maintain full conversational continuity with the preceding discussion.
- Directly address the user's specific request (e.g., simplified breakdown, practical explanation, translation, or scenario question).
- Stay strictly grounded in the statutory provisions already provided in the active retrieved legal context.
- Keep the explanation clear, accessible, and responsive to the user's instructions while preserving statutory citation integrity.
""",
}


def build_system_prompt(intent: dict[str, Any]) -> str:
    """Assemble system prompt based on query intent."""
    intent_type = intent.get("intent", "MIXED")
    domain_block = DOMAIN_INSTRUCTIONS.get(intent_type, DOMAIN_INSTRUCTIONS["MIXED"])
    return BASE_SYSTEM_PROMPT + "\n\n" + domain_block


def iter_openrouter_tokens(messages: list[dict[str, str]]) -> Iterator[str]:
    """Yield streamed completion tokens from OpenRouter."""
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is missing in .env file.")

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": messages,
        "stream": True,
        "temperature": 0.1,
    }

    resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"OpenRouter API error {resp.status_code}: {resp.text}")

    # OpenRouter SSE omits charset=utf-8; force UTF-8 so smart quotes, dashes, and Devanagari never mojibake.
    resp.encoding = "utf-8"
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        data_str = line[6:].strip()
        if data_str == "[DONE]":
            break
        try:
            delta = json.loads(data_str)["choices"][0]["delta"].get("content", "")
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError):
            continue
        if delta:
            yield delta


def stream_openrouter(messages: list[dict[str, str]]) -> str:
    """Stream response from OpenRouter to stdout and return the full text."""
    full_response = []
    for delta in iter_openrouter_tokens(messages):
        sys.stdout.write(delta)
        sys.stdout.flush()
        full_response.append(delta)

    print()
    return "".join(full_response)


# ============================================================================
# Session & User Interface
# ============================================================================

def print_banner():
    banner = """
================================================================================
           NEPAL LEGAL AI ASSISTANT (SAMVIDHAN & NYAYA)
       Constitution (2015) + Criminal Procedure Code (2017)
             Two-Tier pgvector Store | OpenRouter LLM
================================================================================
"""
    print(banner)


def select_or_create_session(user: dict[str, Any]) -> dict[str, Any]:
    """Allows user to resume an existing conversation or start a new one."""
    sessions = auth_service.get_user_chat_sessions(user["id"])

    print("\n------------------------------------------------------------")
    print("CONVERSATION SESSIONS:")
    print("  [0] Start New Conversation")
    for idx, s in enumerate(sessions, 1):
        dt = s["created_at"].strftime("%Y-%m-%d %H:%M") if hasattr(s["created_at"], "strftime") else str(s["created_at"])[:16]
        msgs = s.get("message_count", 0)
        mode = s.get("chat_mode", "all_laws")
        print(f"  [{idx}] {s['title']} ({msgs} msgs, mode: {mode}, created: {dt})")
    print("------------------------------------------------------------")

    choice = input("Select a session (or 0 for new): ").strip()
    if choice and choice != "0" and choice.isdigit():
        sel_idx = int(choice) - 1
        if 0 <= sel_idx < len(sessions):
            return sessions[sel_idx]

    # Create new session
    title = input("Enter a title for this chat (press Enter for 'Legal Consultation'): ").strip()
    if not title:
        title = "Legal Consultation"

    print("\nSelect Legal Scope:")
    print("  [1] All Laws (Constitution + Criminal Procedure Code) [Recommended]")
    print("  [2] The National Criminal Procedure (Code) Act, 2017")
    print("  [3] Constitution of Nepal, 2015")
    mode_choice = input("Select scope (1-3, default 1): ").strip()

    if mode_choice == "2":
        chat_mode = "criminal_procedure"
    elif mode_choice == "3":
        chat_mode = "constitution"
    else:
        chat_mode = "all_laws"

    return auth_service.create_chat_session(user["id"], title=title, chat_mode=chat_mode)


def is_follow_up_heuristic(prompt: str) -> bool:
    """Fast zero-latency check for common conversational follow-up patterns."""
    p = prompt.strip().lower()

    # 1. Simplification and explanation directives
    if re.search(r"\b(in\s+simple\s+terms?|simple\s+terms?|explain\s+simply|in\s+simple\s+words?|simplify|simplification|layman(?:'s)?\s+terms?|make\s+it\s+simple|easy\s+to\s+understand|simply\s+put|plain\s+english|plain\s+terms?)\b", p):
        return True

    # 2. Meta-inquiry about prior discussion / situation
    if re.search(r"\b(what\s+do\s+you\s+think\s+about\s+(?:this|that|it|the\s+situation)|what\s+does\s+(?:that|this)\s+mean|why\s+is\s+that|what\s+do\s+you\s+mean|elaborate\s+on\s+(?:this|that)|tell\s+me\s+more\s+about\s+(?:this|that))\b", p):
        return True
    if p in {"why?", "why", "how come?", "how come", "how so?", "how so", "explain", "explain please", "elaborate"}:
        return True

    # 3. Summarization and formatting requests
    if re.search(r"\b(summarize\s+(?:this|that|the\s+above|it)?|summarise\s+(?:this|that|the\s+above|it)?|in\s+bullet\s+points?|bullet\s+points?|give\s+me\s+a\s+summary|tldr)\b", p):
        return True

    # 4. Translation requests
    if re.search(r"\b(translate\s+(?:this|that|it\s+)?(?:to|into)\s+nepali|in\s+nepali|nepali\s+ma|translate\s+(?:this|that|it\s+)?(?:to|into)\s+english)\b", p):
        return True

    # 5. Drafting assistance based on active discussion
    if re.search(r"\b((?:draft|write)\s+(?:an?\s+)?(?:application|petition|fir|letter|sample|notice)\s+(?:based\s+on\s+this|for\s+this|for\s+the\s+above|regarding\s+this)?)\b", p):
        return True

    # 6. Direct referential questions on the active scenario
    if re.search(r"^(what\s+kinds?\s+of\s+charges|what\s+charges|who\s+will\s+be\s+charged|can\s+he\s+be|will\s+he\s+be|what\s+about\s+the\s+person|what\s+about\s+the\s+accused|what\s+about\s+him|what\s+about\s+her)\b", p):
        return True

    return False


@dataclass
class RetrievalCache:
    """Per-session cache of the last retrieved statutory context, reused for conversational follow-ups."""

    combined_context: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_active(self) -> bool:
        return bool(self.combined_context and self.sources)

    def clear(self) -> None:
        self.combined_context = ""
        self.sources = []
        self.citations = []


@dataclass
class PreparedTurn:
    messages: list[dict[str, str]]
    citations: list[dict[str, Any]]
    is_follow_up: bool


def assemble_context(hydrated: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Render hydrated statutory provisions and real Supreme Court precedents into two-part prompt context."""
    statute_blocks: list[str] = []
    precedent_blocks: list[str] = []
    citations_metadata = []

    for doc in hydrated:
        doc_name = doc.get("document_title") or doc.get("document_id", "Nepal Law")
        ref_name = doc.get("structural_ref") or doc.get("title", "")
        parent_title = doc.get("parent_title", "")
        parent_num = doc.get("parent_number")
        page_num = doc.get("page")
        content = doc.get("content", "")
        if doc.get("doc_category") == "precedent":
            rel_desc = doc.get("relationship_description") or ""
            rel_line = f"STATUTORY CONNECTION: {rel_desc}\n" if rel_desc else ""
            block = (
                f"--- SOURCE: {doc_name} | {ref_name} ---\n"
                f"=== [REAL SUPREME COURT PRECEDENT (NEPAL KANOON PATRIKA)] ===\n"
                f"{rel_line}"
                f"{content}\n"
            )
            precedent_blocks.append(block)
        elif doc.get("is_cross_ref"):
            scope = doc.get("ref_scope", "INTRA_DOCUMENT")
            scope_label = (
                "=== [CROSS-DOCUMENT REFERENCE: CITED ACROSS DIFFERENT LEGISLATION] ==="
                if scope == "CROSS_DOCUMENT"
                else "=== [INTRA-DOCUMENT REFERENCE: CITED WITHIN THE SAME ACT] ==="
            )
            rel_desc = doc.get("relationship_description") or doc.get("relationship_label") or "Referred statutory provision"
            block = (
                f"--- SOURCE: {doc_name} | {ref_name} ---\n"
                f"{scope_label}\n"
                f"LEGAL RELATIONSHIP: {rel_desc}\n"
                f"Governing Act: {doc_name} | Chapter/Part: {parent_title} (No. {parent_num}) | Citation: {ref_name} | Page: {page_num}\n"
                f"{content}\n"
            )
            statute_blocks.append(block)
        else:
            block = (
                f"--- SOURCE: {doc_name} | {ref_name} [PRIMARY GOVERNING PROVISION] ---\n"
                f"Governing Act: {doc_name} | Chapter/Part: {parent_title} (No. {parent_num}) | Citation: {ref_name} | Page: {page_num}\n"
                f"{content}\n"
            )
            statute_blocks.append(block)

        citations_metadata.append({
            "document_id": doc.get("document_id"),
            "document_title": doc_name,
            "structural_ref": ref_name,
            "unit_number": doc.get("unit_number"),
            "page": page_num,
            "title": doc.get("title"),
            "content": content,
            "doc_category": doc.get("doc_category", "act"),
            "is_cross_ref": doc.get("is_cross_ref", False),
            "ref_scope": doc.get("ref_scope", "INTRA_DOCUMENT"),
            "relationship_description": doc.get("relationship_description", ""),
        })

    sections: list[str] = []
    if statute_blocks:
        sections.append("================ PART 1: RETRIEVED LAWS & STATUTES ================\n" + "\n".join(statute_blocks))
    if precedent_blocks:
        sections.append(
            "================ PART 2: RELATED REAL-WORLD SUPREME COURT CASES (NKP) ================\n"
            + "\n".join(precedent_blocks)
        )

    return "\n\n".join(sections), citations_metadata


def _resolve_intent(
    prompt: str,
    recent_history: list[dict[str, Any]],
    cache: RetrievalCache,
) -> tuple[dict[str, Any], bool]:
    """Return (intent, is_follow_up), using the zero-cost heuristic before the LLM classifier."""
    has_active_context = cache.is_active

    if has_active_context and recent_history and is_follow_up_heuristic(prompt):
        print("\n[Conversational Mode] Reusing active statutory context (zero retrieval delay)...")
        return {
            "intent": "FOLLOW_UP",
            "reasoning": "Conversational follow-up on active legal context",
            "suggested_provisions": [],
        }, True

    print("\n[1/5] Classifying query intent...")
    intent = classify_query_intent(
        prompt,
        recent_history=recent_history if has_active_context else None,
        has_active_context=has_active_context,
    )
    intent_type = intent.get("intent", "MIXED")

    if intent_type == "FOLLOW_UP" and has_active_context:
        print("       Domain: FOLLOW_UP (Referencing active discussion)")
        print("       [Conversational Mode] Reusing active statutory context (zero retrieval delay)...")
        return intent, True

    print(f"       Domain: {intent_type}")
    if intent.get("suggested_provisions"):
        print(f"       Suggested Provisions: {intent['suggested_provisions']}")
    return intent, False


def _retrieve_fresh_context(prompt: str, intent: dict[str, Any], chat_mode: str, cache: RetrievalCache) -> None:
    """Run Layers 2-5 and store the assembled context in the cache."""
    print("[2/5] Decomposing into sub-queries...")
    sub_queries = decompose_query(prompt, intent)
    print(f"       Generated {len(sub_queries)} search angles")

    print("[3/5] Retrieving Statutes + Real Supreme Court Cases in parallel (1 batched embedding)...")
    doc_filter = None if chat_mode == "all_laws" else chat_mode
    batched_embs = get_query_embeddings_batch(sub_queries)
    primary_emb = batched_embs[0] if batched_embs else None

    with ThreadPoolExecutor(max_workers=2) as pool:
        statute_future = pool.submit(
            retrieve_multi_query,
            sub_queries,
            10,
            doc_filter,
            prompt,
            intent.get("suggested_provisions", []),
            batched_embs,
        )
        case_future = pool.submit(_search_precedent_candidates, prompt, primary_emb, 2)
        candidates = statute_future.result()
        precomputed_case_map = case_future.result()

    print(f"       Retrieved {len(candidates)} candidate provisions & {len(precomputed_case_map)} precedent candidates")

    candidates = expand_with_cross_references(candidates, intent)

    print("[4/5] Reranking candidates...")
    reranked = rerank_candidates(prompt, candidates, intent, top_k=8)
    print(f"       Top {len(reranked)} provisions selected")

    hydrated = hydrate_parent_context(reranked)

    relevant_cases = retrieve_relevant_cases(
        prompt,
        hydrated,
        top_k=2,
        query_emb=primary_emb,
        precomputed_case_map=precomputed_case_map,
    )
    if relevant_cases:
        print(f"       Connected {len(relevant_cases)} relevant Supreme Court precedent(s)")
        hydrated = hydrated + relevant_cases

    print("[5/5] Assembling statutory, constitutional & precedent prompt...")
    combined_context, citations_metadata = assemble_context(hydrated)
    cache.sources = hydrated
    cache.combined_context = combined_context
    cache.citations = citations_metadata


def _build_messages(
    prompt: str,
    intent: dict[str, Any],
    recent_history: list[dict[str, Any]],
    combined_context: str,
    is_follow_up: bool,
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": build_system_prompt(intent)}]
    for h in recent_history:
        messages.append({"role": h["role"], "content": h["content"]})

    if is_follow_up:
        user_turn_content = f"""CONVERSATIONAL MODE: Follow-up question / clarification on the active legal scenario.

ACTIVE RETRIEVED LEGAL CONTEXT (LAWS, STATUTES & REAL SUPREME COURT CASES):
{combined_context}

USER FOLLOW-UP / INSTRUCTION:
{prompt}

Please answer the user's follow-up directly, keeping consistency with the previous analysis and grounding every legal point with inline in-text citations to the statutes and (where relevant) Supreme Court precedents above."""
    else:
        user_turn_content = f"""QUERY INTENT: {intent.get('intent', 'MIXED')}
{f"ANALYSIS FOCUS: {intent.get('reasoning', '')}" if intent.get('reasoning') else ""}

RETRIEVED LEGAL CONTEXT:
{combined_context}

USER QUESTION / SCENARIO:
{prompt}

Please answer the user's question clearly using clean `###` headings and concise bullet points (never a single dense paragraph):
1. Explain the governing laws/statutes from PART 1 with inline in-text Article/Section citations right inside your prose.
2. If PART 2 contains relevant real-world Supreme Court case(s), weave a brief inline citation where relevant AND present each case under `### How the Supreme Court Has Applied This` as a clean blockquote (`>`) card with **What Happened**, **What the Court Held**, and **Connection to the Law**. If PART 2 is absent or no case genuinely applies, omit that section cleanly."""

    messages.append({"role": "user", "content": user_turn_content})
    return messages


def prepare_turn(
    prompt: str,
    chat_mode: str,
    recent_history: list[dict[str, Any]],
    cache: RetrievalCache,
) -> PreparedTurn:
    """Route the turn (follow-up vs fresh retrieval) and build the LLM messages. Shared by CLI and web API."""
    intent, is_follow_up = _resolve_intent(prompt, recent_history, cache)
    if not is_follow_up:
        _retrieve_fresh_context(prompt, intent, chat_mode, cache)
    messages = _build_messages(prompt, intent, recent_history, cache.combined_context, is_follow_up)
    return PreparedTurn(messages=messages, citations=cache.citations, is_follow_up=is_follow_up)


def chat_loop(user: dict[str, Any], session: dict[str, Any]):
    chat_mode = session.get("chat_mode", "all_laws")
    mode_desc = {
        "all_laws": "All Nepali Laws (Constitution + Criminal Procedure Code)",
        "criminal_procedure": "The National Criminal Procedure (Code) Act, 2017",
        "constitution": "The Constitution of Nepal, 2015",
    }.get(chat_mode, "All Laws")

    print("\n" + "=" * 70)
    print(f"SESSION: {session['title']}")
    print(f"SCOPE:   {mode_desc}")
    print("Ask any question regarding Nepali constitutional or criminal procedural law.")
    print("Commands: /history, /sessions, /sources, /upload, /reset, /exit")
    print("=" * 70)

    cache = RetrievalCache()

    while True:
        try:
            prompt = input("\nYou > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat session...")
            break

        if not prompt:
            continue

        if prompt.lower() in ("/exit", "/quit", "/back"):
            break
        elif prompt.lower() == "/history":
            history = auth_service.get_chat_history(session["id"], user["id"])
            print(f"\n--- SESSION HISTORY ({len(history)} messages) ---")
            for msg in history:
                speaker = "YOU" if msg["role"] == "user" else "LEGAL AI"
                print(f"\n[{speaker}]:")
                print(msg["content"])
            print("--- END HISTORY ---\n")
            continue
        elif prompt.lower() == "/sources":
            if not cache.sources:
                print("\nNo sources retrieved yet for this session.\n")
            else:
                print("\n--- RETRIEVED SOURCES FOR LAST ANSWER ---")
                for s in cache.sources:
                    doc = s.get("document_title") or s.get("document_id", "")
                    ref = s.get("structural_ref") or s.get("title", "")
                    title = s.get("title") or ""
                    page = s.get("page")
                    if s.get("is_cross_ref"):
                        scope = s.get("ref_scope", "INTRA_DOCUMENT")
                        tag = "[CROSS-DOCUMENT REF]" if scope == "CROSS_DOCUMENT" else "[INTRA-DOCUMENT REF]"
                        rel_info = s.get("relationship_description") or s.get("relationship_label") or ""
                        print(f"  {tag} {doc} | {ref}: {title} (Page {page})")
                        if rel_info:
                            print(f"     └─ Relation: {rel_info}")
                    else:
                        print(f"  [PRIMARY GOVERNING] {doc} | {ref}: {title} (Page {page})")
                print("------------------------------------------\n")
            continue
        elif prompt.lower() == "/sessions":
            session = select_or_create_session(user)
            chat_mode = session.get("chat_mode", "all_laws")
            cache.clear()
            print(f"\nSwitched to session: {session['title']} (Mode: {chat_mode})\n")
            continue
        elif prompt.lower() == "/reset":
            cache.clear()
            print("\n[RESET] Active retrieval context cleared. Next inquiry will perform a fresh search.\n")
            continue
        elif prompt.lower().startswith("/upload"):
            parts = prompt.split(maxsplit=1)
            if len(parts) < 2:
                path_str = input("Enter path to PDF document to upload: ").strip()
            else:
                path_str = parts[1].strip().strip('"').strip("'")
            if path_str:
                try:
                    import document_uploader
                    document_uploader.upload_legal_document(path_str, user_id=user["id"])
                except Exception as e:
                    print(f"\n[ERROR] Document upload failed: {e}\n")
            continue

        history = auth_service.get_chat_history(session["id"], user["id"])
        turn = prepare_turn(prompt, chat_mode, history[-6:], cache)

        # Stream LLM Response
        print("\n" + "=" * 70)
        print("LEGAL AI:")
        print("=" * 70)
        try:
            ai_response = stream_openrouter(turn.messages)
        except Exception as e:
            print(f"\n[ERROR] Generation failed: {e}")
            continue

        # Save conversation turn
        auth_service.add_chat_message(
            session_id=session["id"],
            user_id=user["id"],
            role="user",
            content=prompt,
        )
        auth_service.add_chat_message(
            session_id=session["id"],
            user_id=user["id"],
            role="assistant",
            content=ai_response,
            sources=turn.citations,
        )

        # Display Citations Footer
        if turn.citations:
            print("\n------------------------------------------------------------")
            print("PRIMARY LEGAL PROVISIONS APPLIED:")
            seen_refs = set()
            for c in turn.citations:
                ref_key = f"{c.get('document_id')}:{c.get('structural_ref')}"
                if ref_key not in seen_refs:
                    seen_refs.add(ref_key)
                    doc_title = c.get("document_title", "")
                    ref = c.get("structural_ref", "")
                    page = c.get("page")
                    xref = " [via Cross-Reference]" if c.get("is_cross_ref") else ""
                    print(f"  * {doc_title} -- {ref}: {c.get('title')} (Page {page}){xref}")
            print("------------------------------------------------------------")


# ============================================================================
# Main Entry Point & Authentication
# ============================================================================

def handle_login() -> dict[str, Any] | None:
    print("\n--- USER LOGIN ---")
    email = input("Email: ").strip()
    password = getpass.getpass("Password: ")
    try:
        user = auth_service.login(email, password)
        print(f"\n[SUCCESS] Login successful! Welcome back, {user['first_name']} {user['last_name']}.")
        return user
    except Exception as e:
        print(f"\n[ERROR] Login failed: {e}")
        return None


def handle_signup() -> dict[str, Any] | None:
    print("\n--- NEW USER SIGNUP ---")
    first_name = input("First Name: ").strip()
    last_name = input("Last Name: ").strip()
    email = input("Email: ").strip()
    password = getpass.getpass("Password (min 8 chars, 1 upper, 1 digit, 1 special): ")
    try:
        user = auth_service.signup(
            first_name=first_name,
            last_name=last_name,
            email=email,
            password=password,
            auto_verify=True,
        )
        print(f"\n[SUCCESS] Account created! Welcome, {user['first_name']}.")
        return user
    except Exception as e:
        print(f"\n[ERROR] Signup failed: {e}")
        return None


def main():
    print_banner()

    graph = get_cloud_citation_graph()
    if graph:
        total_edges = sum(len(v) for v in graph.values())
        print(f"[INIT] Cloud citation graph loaded from Supabase: {total_edges} edges across {len(graph)} source provisions")

    current_user = None
    while current_user is None:
        print("\nMAIN MENU:")
        print("  [1] Log In")
        print("  [2] Sign Up")
        print("  [3] Exit")
        choice = input("\nSelect an option (1-3): ").strip()
        if choice == "1":
            current_user = handle_login()
        elif choice == "2":
            current_user = handle_signup()
        elif choice == "3":
            print("\nGoodbye!")
            sys.exit(0)

    session = select_or_create_session(current_user)
    chat_loop(current_user, session)


if __name__ == "__main__":
    main()
