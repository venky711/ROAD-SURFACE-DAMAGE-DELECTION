"""SQLAlchemy database engine, session factory, and initialization helpers."""

from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import BACKEND_ROOT, settings


def _resolved_database_url() -> str:
    url = settings.DATABASE_URL
    prefix = "sqlite:///./"
    if url.startswith(prefix):
        rel = url[len(prefix) :]
        return f"sqlite:///{(BACKEND_ROOT / rel).resolve().as_posix()}"
    return url


RESOLVED_DATABASE_URL = _resolved_database_url()

connect_args = (
    {"check_same_thread": False}
    if RESOLVED_DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    RESOLVED_DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy ORM models."""


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create database tables if they do not already exist."""
    from app.models import analysis  # noqa: F401

    Base.metadata.create_all(bind=engine)
