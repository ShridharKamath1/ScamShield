"""FastAPI application entrypoint for ScamShield."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import PROJECT_ROOT, get_settings
from backend.database.session import init_db
from backend.ml_engine.predict import predictor
from backend.routes.analysis import router as api_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and load the ML singleton once at startup."""
    logger.info("Starting ScamShield backend...")
    init_db()
    predictor.load()
    yield
    logger.info("Shutting down ScamShield backend.")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="ScamShield API",
        description=(
            "Intelligent SMS Scam Detection & Risk Analysis API combining adversarial "
            "NLP preprocessing, ensemble machine learning, offline URL/sender heuristics, "
            "local feature attribution, and privacy-first SQLite persistence."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS configuration
    allow_all = settings.cors_origins_list == ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else settings.cors_origins_list,
        allow_credentials=not allow_all,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    # Security response headers
    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    # Mount REST API
    app.include_router(api_router)

    # Serve frontend assets
    frontend_dir: Path = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        css_dir = frontend_dir / "css"
        js_dir = frontend_dir / "js"
        assets_dir = frontend_dir / "assets"
        if css_dir.exists():
            app.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
        if js_dir.exists():
            app.mount("/js", StaticFiles(directory=str(js_dir)), name="js")
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(str(frontend_dir / "index.html"))
    else:
        @app.get("/", include_in_schema=False)
        def root_fallback():
            return JSONResponse({"name": settings.app_name, "docs": "/docs", "health": "/api/health"})

    return app


app = create_app()
