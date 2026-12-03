"""BIGCHUNK 2.0 (SkyWatch) FastAPI Application Entry Point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes.system import router as api_router
from backend.config.settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bigchunk.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_directories()
    logger.info("Starting %s v%s", settings.PROJECT_NAME, settings.VERSION)
    yield
    logger.info("Shutting down %s", settings.PROJECT_NAME)


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=settings.DESCRIPTION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")


@app.get("/", summary="BIGCHUNK 2.0 Root Discovery")
async def root() -> Dict[str, Any]:
    return {
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "problem_statement": "SIH26082 — Hybrid Physics-Informed Atmospheric Forecasting",
        "docs": "/docs",
        "endpoints": [
            "GET /api/health",
            "GET /api/stations",
            "GET /api/data/status",
            "POST /api/data/refresh",
            "POST /api/forecast/generate",
            "GET /api/forecast/latest",
            "GET /api/forecast/history",
            "GET /api/diagnostics/inversion",
            "GET /api/diagnostics/emissions",
            "GET /api/diagnostics/dispersion",
            "GET /api/model/status",
            "POST /api/model/train",
            "POST /api/simulate",
        ],
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    safe_msg = settings.redact_secrets(str(exc))
    logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, safe_msg, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "message": safe_msg},
    )
