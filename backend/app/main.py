"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import settings
from app.core.database import init_db
from app.services.detector_service import detector_service


settings.ensure_directories()
init_db()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure directories, SQLite tables, and model load on startup."""
    settings.ensure_directories()
    init_db()
    detector_service.load_model()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Computer Vision & Deep Learning API for automated road surface damage "
        "detection, severity estimation, video tracking, and PDF inspection reporting."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/")
def root():
    """Root landing endpoint."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/api/health",
    }
