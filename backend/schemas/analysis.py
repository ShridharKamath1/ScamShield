"""Pydantic v2 request and response schemas for ScamShield API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AnalyzeRequest(BaseModel):
    """Input payload for POST /api/analyze."""

    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Raw SMS text message to inspect for scam/smishing risk.",
        examples=["USPS: Your package is on hold. Pay $2.99 fee at http://usps-help.xyz"],
    )

    @field_validator("message")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("SMS message cannot be empty or whitespace only.")
        return value


class TermAttribution(BaseModel):
    term: str
    raw_feature: str
    feature_type: Literal["word_ngram", "char_ngram"]
    contribution: float
    direction: Literal["scam", "legitimate"]


class MLAttribution(BaseModel):
    source_estimator: str
    method: str
    scam_pushing_terms: List[TermAttribution] = Field(default_factory=list)
    legit_pushing_terms: List[TermAttribution] = Field(default_factory=list)
    note: str


class BehavioralIndicator(BaseModel):
    category: str
    label: str
    severity_points: int
    matches: List[str] = Field(default_factory=list)
    reason: str


class SuspiciousSpan(BaseModel):
    text: str
    category: str
    label: str
    severity: Literal["low", "medium", "high"]


class UrlFinding(BaseModel):
    url: str
    domain: str
    host: str
    tld: str
    port: Optional[int] = None
    is_ip: bool
    is_shortener: bool
    is_punycode: bool
    is_allowlisted: bool
    is_blocklisted: bool
    risk_tag: Literal["low", "medium", "high"]
    severity_score: int
    flags: List[str] = Field(default_factory=list)


class PhoneIndicator(BaseModel):
    number: str
    digits_only: str
    flag_level: Literal["info", "low", "medium", "high"]
    notes: List[str] = Field(default_factory=list)


class SubScores(BaseModel):
    ml_score: float
    url_score: float
    behavioral_score: float
    obfuscation_score: float
    heuristic_score: float


class ScoringDetails(BaseModel):
    formula: str
    weights: Dict[str, Any]
    ml_threshold: float
    ml_flagged_at_threshold: bool
    guardrails_applied: List[str] = Field(default_factory=list)


class ExplanationBreakdown(BaseModel):
    ml_summary: List[str] = Field(default_factory=list)
    heuristic_summary: List[str] = Field(default_factory=list)
    summary_headline: str


class AnalyzeResponse(BaseModel):
    """Full structured response returned by POST /api/analyze."""

    id: int
    created_at: datetime
    message_hash: str
    message_preview: str
    storage_mode: str

    prediction: Literal["Scam", "Legitimate"]
    is_scam: bool
    scam_category: Optional[str] = None
    ml_confidence: float = Field(..., ge=0.0, le=1.0)
    legitimate_probability: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_level: Literal["Low", "Medium", "High"]

    sub_scores: SubScores
    scoring_details: ScoringDetails
    suspicious_terms: List[TermAttribution] = Field(default_factory=list)
    legit_terms: List[TermAttribution] = Field(default_factory=list)
    ml_attribution: MLAttribution
    suspicious_spans: List[SuspiciousSpan] = Field(default_factory=list)
    indicators: List[BehavioralIndicator] = Field(default_factory=list)
    url_findings: List[UrlFinding] = Field(default_factory=list)
    phone_indicators: List[PhoneIndicator] = Field(default_factory=list)
    obfuscation_cues: List[str] = Field(default_factory=list)
    explanations: ExplanationBreakdown
    safety_actions: List[str] = Field(default_factory=list)
    normalized_preview: str
    model_info: Dict[str, Any]
    processing_time_ms: float
    disclaimer: str


class HistoryItemSummary(BaseModel):
    """Lightweight summary record for paginated GET /api/history."""

    id: int
    created_at: datetime
    message_hash: str
    message_preview: str
    storage_mode: str
    message_length: int
    prediction: Literal["Scam", "Legitimate"]
    is_scam: bool
    scam_category: Optional[str] = None
    ml_confidence: float
    risk_score: float
    risk_level: Literal["Low", "Medium", "High"]
    url_count: int
    indicator_count: int


class HistoryListResponse(BaseModel):
    items: List[HistoryItemSummary]
    total: int
    page: int
    page_size: int
    total_pages: int


class HistoryDetailResponse(BaseModel):
    id: int
    created_at: datetime
    message_hash: str
    message_preview: str
    raw_message: Optional[str] = None
    storage_mode: str
    message_length: int
    prediction: Literal["Scam", "Legitimate"]
    is_scam: bool
    scam_category: Optional[str] = None
    ml_confidence: float
    risk_score: float
    risk_level: Literal["Low", "Medium", "High"]
    sub_scores: Dict[str, Any]
    indicators: List[Dict[str, Any]]
    url_findings: List[Dict[str, Any]]
    phone_indicators: List[Dict[str, Any]]
    explanations: Dict[str, Any]
    safety_actions: List[str]
    suspicious_terms: List[Dict[str, Any]]
    legit_terms: List[Dict[str, Any]]
    suspicious_spans: List[Dict[str, Any]]
    obfuscation_cues: List[str]
    model_version: str
    disclaimer: str


class DeleteResponse(BaseModel):
    deleted: bool
    id: int


class DailyVolumePoint(BaseModel):
    date: str
    total: int
    scam: int
    legitimate: int


class DashboardStatsResponse(BaseModel):
    total_analyzed: int
    scams_detected: int
    legitimate_count: int
    high_risk_count: int
    detection_rate_pct: float
    avg_risk_score: float
    risk_distribution: Dict[str, int]
    category_breakdown: Dict[str, int]
    daily_volume: List[DailyVolumePoint]
    recent_activity: List[HistoryItemSummary]
    privacy_mode: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_label: Optional[str] = None
    database_connected: bool
    privacy_store_raw: bool
    version: str
    message: Optional[str] = None
