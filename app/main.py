"""FastAPI application entry point and HTTP routes for ZynqAI."""

import logging
import time
import traceback
import uuid
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.generation import generate_grounded_answer
from app.guardrails import validate_upload_file, validate_user_question
from app.ingestion import get_vector_store
from app.retrieval import retrieve_relevant_chunks
from app.schemas import (
    AnswerResponse,
    DocumentListResponse,
    DocumentMetadata,
    ErrorResponse,
    QuestionRequest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("zynqai")
settings = get_settings()

app = FastAPI(
    title=f"{settings.APP_NAME} — Production RAG Service",
    description="Upload PDF and DOCX documents and ask grounded questions with verified citations.",
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        logger.error("request_id=%s unhandled_error=%s\n%s", request_id, exc, traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="HTTP_500",
                detail=f"{type(exc).__name__}: {exc}",
                request_id=request_id,
            ).model_dump(),
        )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request: Request, exc: HTTPException):
    req_id = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=f"HTTP_{exc.status_code}",
            detail=str(exc.detail),
            request_id=req_id,
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    req_id = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error="HTTP_422",
            detail=str(exc.errors()),
            request_id=req_id,
        ).model_dump(),
    )


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health", tags=["System"], summary="Service health check")
async def health_check():
    store = get_vector_store()
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "indexed_documents": len(store.list_documents()),
        "indexed_chunks": store.count(),
    }


@app.post(
    "/api/documents",
    response_model=DocumentMetadata,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    summary="Upload and ingest a PDF or DOCX document",
    responses={
        400: {"model": ErrorResponse, "description": "Empty or unreadable document"},
        409: {"model": ErrorResponse, "description": "Duplicate document already exists"},
        415: {"model": ErrorResponse, "description": "Unsupported media type"},
    },
)
async def upload_document(file: UploadFile = File(...)):
    file_bytes = await file.read()
    ext = validate_upload_file(file.filename, file_bytes)
    store = get_vector_store()
    return await store.ingest_document(
        filename=file.filename or "untitled",
        file_ext=ext,
        file_bytes=file_bytes,
    )


@app.get(
    "/api/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="List all ingested documents",
)
async def list_documents():
    store = get_vector_store()
    docs = store.list_documents()
    return DocumentListResponse(total=len(docs), documents=docs)


@app.delete(
    "/api/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Documents"],
    summary="Delete a document and purge its vectors",
    responses={404: {"model": ErrorResponse, "description": "Document not found"}},
)
async def delete_document(document_id: str):
    store = get_vector_store()
    await store.delete_document(document_id)
    return None


@app.post(
    "/api/ask",
    response_model=AnswerResponse,
    status_code=status.HTTP_200_OK,
    tags=["Question Answering"],
    summary="Ask a grounded question over uploaded documents",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid or blocked question"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "Upstream LLM or vector DB error"},
    },
)
async def ask_question(request: Request, payload: QuestionRequest):
    start_time = time.perf_counter()
    req_id = getattr(request.state, "request_id", str(uuid.uuid4())[:8])

    clean_question = validate_user_question(payload.question)
    retrieved_chunks = await retrieve_relevant_chunks(
        question=clean_question,
        top_k=payload.top_k,
    )
    answer, is_grounded, citations = await generate_grounded_answer(
        question=clean_question,
        retrieved_chunks=retrieved_chunks,
    )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return AnswerResponse(
        request_id=req_id,
        question=clean_question,
        answer=answer,
        is_grounded=is_grounded,
        citations=citations,
        retrieved_count=len(retrieved_chunks),
        retrieved_chunks=retrieved_chunks,
        latency_ms=latency_ms,
    )
