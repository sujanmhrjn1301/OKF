"""
api.py -- FastAPI web layer for the Nepal Legal AI assistant.

Thin HTTP adapter only: validates input, authenticates via a signed HttpOnly cookie,
enforces per-user ownership of sessions, and delegates to auth_service, chat_cli
(retrieval engine) and document_uploader. Serves the single-page UI from static/index.html.

Run locally:  uvicorn api:app --reload
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections import OrderedDict
from collections.abc import Iterator
from enum import Enum
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import unquote
from uuid import UUID

import psycopg2
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

import auth_service
import web_session
from chat_cli import RetrievalCache, iter_openrouter_tokens, prepare_turn

logger = logging.getLogger("okf.api")

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "static" / "index.html"
COOKIE_NAME = "okf_session"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true").lower() != "false"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
HISTORY_WINDOW = 6

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; img-src 'self' data:; "
        "connect-src 'self'; frame-src 'self'; frame-ancestors 'self'; base-uri 'none'; form-action 'self'"
    ),
}

app = FastAPI(title="Nepal Legal AI", docs_url=None, redoc_url=None, openapi_url=None)


# ============================================================================
# Request Schemas (unknown fields rejected)
# ============================================================================

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginRequest(StrictModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class SignupRequest(StrictModel):
    first_name: str = Field(min_length=1, max_length=80)
    last_name: str = Field(min_length=1, max_length=80)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)
    confirm_password: str = Field(min_length=6, max_length=128)
    profession: str | None = Field(default=None, max_length=120)
    organization: str | None = Field(default=None, max_length=120)


class EmailRequest(StrictModel):
    email: str = Field(min_length=3, max_length=254)


class OtpVerifyRequest(StrictModel):
    email: str = Field(min_length=3, max_length=254)
    otp_code: str = Field(pattern=r"^\d{6}$")


class ChatMode(str, Enum):
    ALL_LAWS = "all_laws"
    CRIMINAL_PROCEDURE = "criminal_procedure"
    CONSTITUTION = "constitution"


class CreateSessionRequest(StrictModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=120)
    chat_mode: ChatMode = ChatMode.ALL_LAWS


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=4000)


# ============================================================================
# Per-session retrieval cache (single-instance deploy; resets on restart)
# ============================================================================

class SessionCacheStore:
    """Bounded LRU of RetrievalCache objects keyed by chat session id."""

    def __init__(self, max_sessions: int = 500) -> None:
        self._items: OrderedDict[str, RetrievalCache] = OrderedDict()
        self._lock = Lock()
        self._max_sessions = max_sessions

    def get(self, session_id: str) -> RetrievalCache:
        with self._lock:
            cache = self._items.pop(session_id, None) or RetrievalCache()
            self._items[session_id] = cache
            while len(self._items) > self._max_sessions:
                self._items.popitem(last=False)
            return cache

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._items.pop(session_id, None)


_retrieval_caches = SessionCacheStore()


# ============================================================================
# Middleware, error mapping & startup
# ============================================================================

@app.on_event("startup")
def _validate_config() -> None:
    web_session.validate_configuration()


@app.middleware("http")
async def _security_headers(request: Request, call_next):  # noqa: ANN001 - Starlette middleware signature
    response = await call_next(request)
    for header, value in SECURITY_HEADERS.items():
        response.headers.setdefault(header, value)
    return response


@app.exception_handler(psycopg2.Error)
async def _database_error(request: Request, exc: psycopg2.Error) -> JSONResponse:
    logger.error("Database error on %s: %s", request.url.path, type(exc).__name__)
    return JSONResponse(status_code=503, content={"detail": "Service temporarily unavailable."})


@app.exception_handler(Exception)
async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _client_error(exc: ValueError) -> HTTPException:
    """auth_service raises ValueError with user-facing validation messages only."""
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


# ============================================================================
# Authentication helpers
# ============================================================================

def _public_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(user["id"]),
        "first_name": user.get("first_name"),
        "last_name": user.get("last_name"),
        "email": user.get("email"),
        "profession": user.get("profession"),
    }


def _set_session_cookie(response: Response, user_id: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        web_session.issue_token(user_id),
        max_age=web_session.SESSION_TTL_SECONDS,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="strict",
        path="/",
    )


def current_user(request: Request) -> dict[str, Any]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated.")
    try:
        user_id = web_session.verify_token(token)
    except web_session.InvalidSessionToken:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired. Please log in again.")

    profile = auth_service.get_user_profile(user_id)
    if not profile or not profile.get("is_active"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated.")
    return profile


def owned_session(session_id: UUID, user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    """Resolve a chat session only if it belongs to the authenticated user (prevents IDOR)."""
    wanted = str(session_id)
    for session in auth_service.get_user_chat_sessions(str(user["id"])):
        if str(session["id"]) == wanted:
            return session
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")


# ============================================================================
# Pages & health
# ============================================================================

@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict[str, str]:
    return {"status": "ok"}


# ============================================================================
# Auth routes
# ============================================================================

@app.post("/api/auth/signup")
def signup(body: SignupRequest) -> dict[str, Any]:
    try:
        return auth_service.initiate_signup(**body.model_dump())
    except ValueError as exc:
        raise _client_error(exc)


@app.post("/api/auth/verify")
def verify_signup(body: OtpVerifyRequest, response: Response) -> dict[str, Any]:
    try:
        user = auth_service.complete_signup(body.email, body.otp_code)
    except ValueError as exc:
        raise _client_error(exc)
    _set_session_cookie(response, str(user["id"]))
    return {"user": _public_user(user)}


@app.post("/api/auth/resend-otp")
def resend_otp(body: EmailRequest) -> dict[str, Any]:
    try:
        return auth_service.resend_signup_otp(body.email)
    except ValueError as exc:
        raise _client_error(exc)


@app.post("/api/auth/login")
def login(body: LoginRequest, response: Response) -> dict[str, Any]:
    try:
        user = auth_service.login(body.email, body.password)
    except ValueError as exc:
        raise _client_error(exc)
    _set_session_cookie(response, str(user["id"]))
    return {"user": _public_user(user)}


@app.post("/api/auth/logout")
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie(COOKIE_NAME, path="/", secure=COOKIE_SECURE, httponly=True, samesite="strict")
    return {"status": "logged_out"}


@app.get("/api/me")
def me(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    return {"user": _public_user(user)}


# ============================================================================
# Chat session routes
# ============================================================================

@app.get("/api/sessions")
def list_sessions(user: dict[str, Any] = Depends(current_user)) -> list[dict[str, Any]]:
    return auth_service.get_user_chat_sessions(str(user["id"]))


@app.post("/api/sessions", status_code=status.HTTP_201_CREATED)
def create_session(body: CreateSessionRequest, user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    return auth_service.create_chat_session(str(user["id"]), title=body.title, chat_mode=body.chat_mode.value)


@app.get("/api/sessions/{session_id}/messages")
def list_messages(
    session: dict[str, Any] = Depends(owned_session),
    user: dict[str, Any] = Depends(current_user),
) -> list[dict[str, Any]]:
    return auth_service.get_chat_history(str(session["id"]), str(user["id"]))


@app.post("/api/sessions/{session_id}/reset")
def reset_context(session: dict[str, Any] = Depends(owned_session)) -> dict[str, str]:
    _retrieval_caches.reset(str(session["id"]))
    return {"status": "context_cleared"}


def _event(event_type: str, **fields: Any) -> str:
    return json.dumps({"type": event_type, **fields}, default=str) + "\n"


def _chat_events(user_id: str, session: dict[str, Any], prompt: str) -> Iterator[str]:
    """NDJSON stream: status -> meta (citations) -> token* -> done | error."""
    session_id = str(session["id"])
    cache = _retrieval_caches.get(session_id)
    try:
        yield _event("status", text="Analyzing your question...")
        history = auth_service.get_chat_history(session_id, user_id)
        turn = prepare_turn(prompt, session.get("chat_mode") or ChatMode.ALL_LAWS.value, history[-HISTORY_WINDOW:], cache)
        yield _event("meta", follow_up=turn.is_follow_up, citations=turn.citations)

        parts: list[str] = []
        for delta in iter_openrouter_tokens(turn.messages):
            parts.append(delta)
            yield _event("token", text=delta)

        auth_service.add_chat_message(session_id=session_id, user_id=user_id, role="user", content=prompt)
        auth_service.add_chat_message(
            session_id=session_id,
            user_id=user_id,
            role="assistant",
            content="".join(parts),
            sources=turn.citations,
        )
        yield _event("done")
    except Exception:
        # Headers are already sent once streaming starts, so failures must be reported in-band.
        logger.exception("Chat turn failed for session")
        yield _event("error", text="The assistant could not complete this answer. Please try again.")


@app.post("/api/sessions/{session_id}/chat")
def chat(
    body: ChatRequest,
    session: dict[str, Any] = Depends(owned_session),
    user: dict[str, Any] = Depends(current_user),
) -> StreamingResponse:
    return StreamingResponse(
        _chat_events(str(user["id"]), session, body.message.strip()),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ============================================================================
# User document routes (isolated in user_vault)
# ============================================================================

def _safe_pdf_filename(raw_name: str) -> str:
    stem = Path(unquote(raw_name or "")).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:80]
    return f"{stem or 'document'}.pdf"


def _ingest_pdf(data: bytes, filename: str, user_id: str) -> dict[str, Any]:
    import document_uploader  # Deferred: pulls in PyMuPDF only when uploads are used.

    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = Path(tmp_dir) / filename
        pdf_path.write_bytes(data)
        return document_uploader.upload_legal_document(pdf_path, auto_confirm=True, user_id=user_id)


@app.get("/api/documents")
def list_documents(user: dict[str, Any] = Depends(current_user)) -> list[dict[str, Any]]:
    return auth_service.list_user_documents(str(user["id"]))


@app.post("/api/documents", status_code=status.HTTP_201_CREATED)
async def upload_document(request: Request, user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="PDF exceeds 15 MB limit.")

    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="PDF exceeds 15 MB limit.")

    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Only PDF files are supported.")

    filename = _safe_pdf_filename(request.headers.get("x-filename", ""))
    try:
        result = await run_in_threadpool(_ingest_pdf, bytes(data), filename, str(user["id"]))
    except ValueError:
        raise HTTPException(status_code=422, detail="Could not parse the document structure.")

    return {
        "document_id": result.get("document_id"),
        "title": result.get("title"),
        "chunks_count": result.get("chunks_count"),
        "citation_edges_count": result.get("citation_edges_count"),
    }


STATIC_PDF_MAP: dict[str, str] = {
    "constitution": "const.pdf",
    "criminal_procedure": "national_criminal_procedure.pdf",
    "national_criminal_procedure": "national_criminal_procedure.pdf",
    "national_penal_code": "national_penal_code.pdf",
    "privacy_act": "privacy_act.pdf",
    "banking_offence_and_punishment_act": "banking_offence_and_punishment_act.pdf",
    "e_commerce_act": "e-commerce_act.pdf",
    "electronic_transaction_act": "electronic_transaction_act.pdf",
    "narcotic_drugs_control_act_2033": "narcotic_drugs_control_act_2033.pdf",
    "right_to_information": "right_to_information.pdf",
}


@app.get("/api/documents/{doc_id}/pdf")
def get_document_pdf(doc_id: str, user: dict[str, Any] = Depends(current_user)) -> FileResponse:
    """Serve PDF inline for side-panel citation verification."""
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", doc_id).lower()
    raw_pdf_dir = BASE_DIR / "data" / "raw_pdf"

    # 1. Match known global Acts / Constitution
    filename = STATIC_PDF_MAP.get(clean_id)
    if filename:
        target = raw_pdf_dir / filename
        if target.exists():
            return FileResponse(target, media_type="application/pdf", headers={"Content-Disposition": f'inline; filename="{target.name}"'})

    # 2. Match raw_pdf directory by clean filename
    for ext_candidate in (raw_pdf_dir / f"{clean_id}.pdf", raw_pdf_dir / f"{clean_id.replace('-', '_')}.pdf"):
        if ext_candidate.exists():
            return FileResponse(ext_candidate, media_type="application/pdf", headers={"Content-Disposition": f'inline; filename="{ext_candidate.name}"'})

    # 3. Match private user documents
    user_docs = auth_service.list_user_documents(str(user["id"]))
    for d in user_docs:
        if str(d.get("id")) == clean_id:
            storage = d.get("storage_path")
            if storage and Path(storage).exists():
                p = Path(storage)
                return FileResponse(p, media_type="application/pdf", headers={"Content-Disposition": f'inline; filename="{p.name}"'})

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF not found.")
