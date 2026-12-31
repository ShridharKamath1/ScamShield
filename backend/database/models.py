"""SQLAlchemy 2.x ORM model for persisted SMS analysis records."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base class for ScamShield SQLAlchemy models."""


class AnalysisRecord(Base):
    """Privacy-safe persisted analysis result."""

    __tablename__ = "analysis_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    # Privacy-first message representation
    message_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    message_preview: Mapped[str] = mapped_column(Text, nullable=False)
    raw_message: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    storage_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="redacted_hash_only")
    message_length: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Prediction & scoring
    prediction: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_scam: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    scam_category: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    ml_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False, index=True)

    # Serialized audit details
    sub_scores_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    indicators_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    url_findings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    phone_indicators_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    explanations_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    safety_actions_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    suspicious_terms_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    legit_terms_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    suspicious_spans_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    obfuscation_cues_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="1.0.0")
