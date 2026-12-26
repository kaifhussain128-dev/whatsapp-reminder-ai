from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    String,
    Text,
    create_engine,
    Index,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import get_settings

settings = get_settings()

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
    future=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def utcnow_naive() -> datetime:
    """Return current UTC time as a naive datetime so SQLite and Postgres behave identically."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    phone = Column(String(32), primary_key=True, index=True)
    timezone = Column(String(64), nullable=False, default=settings.DEFAULT_TIMEZONE)
    last_inbound_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow_naive)


class Reminder(Base):
    __tablename__ = "reminders"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_phone = Column(String(32), nullable=False, index=True)
    task = Column(Text, nullable=False)
    remind_at = Column(DateTime, nullable=False, index=True)  # UTC naive
    recurrence = Column(String(16), nullable=False, default="none")  # none|daily|weekly|monthly
    status = Column(String(16), nullable=False, default="pending", index=True)  # pending|sending|sent|cancelled|failed
    retry_count = Column(Integer, nullable=False, default=0)
    next_retry_at = Column(DateTime, nullable=True, index=True)
    last_error = Column(Text, nullable=True)
    updated_at = Column(DateTime, nullable=False, default=utcnow_naive, onupdate=utcnow_naive)
    created_at = Column(DateTime, nullable=False, default=utcnow_naive)

    __table_args__ = (Index("ix_reminders_status_remind_at", "status", "remind_at"),)


class ProcessedMessage(Base):
    __tablename__ = "processed_messages"

    wamid = Column(String(128), primary_key=True)
    received_at = Column(DateTime, nullable=False, default=utcnow_naive, index=True)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
