"""SQLAlchemy 2.x service layer for storing, querying, and aggregating analysis history."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, func, or_, select
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database.models import AnalysisRecord
from backend.ml_engine.predict import PREDICTION_DISCLAIMER
from backend.services.redaction import prepare_storage_payload


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def save_analysis_record(
    db: Session,
    raw_message: str,
    result: Dict[str, Any],
) -> AnalysisRecord:
    """Persist a privacy-safe SMS analysis record to SQLite."""
    settings = get_settings()
    privacy = prepare_storage_payload(raw_message, store_raw=settings.store_raw_messages)

    record = AnalysisRecord(
        message_hash=privacy["message_hash"] or "",
        message_preview=privacy["message_preview"] or "",
        raw_message=privacy["raw_message"],
        storage_mode=privacy["storage_mode"] or "redacted_hash_only",
        message_length=len(raw_message),
        prediction=result["prediction"],
        is_scam=bool(result["is_scam"]),
        scam_category=result.get("scam_category"),
        ml_confidence=float(result["ml_confidence"]),
        risk_score=float(result["risk_score"]),
        risk_level=result["risk_level"],
        sub_scores_json=json.dumps(result.get("sub_scores", {})),
        indicators_json=json.dumps(result.get("indicators", [])),
        url_findings_json=json.dumps(result.get("url_findings", [])),
        phone_indicators_json=json.dumps(result.get("phone_indicators", [])),
        explanations_json=json.dumps(result.get("explanations", {})),
        safety_actions_json=json.dumps(result.get("safety_actions", [])),
        suspicious_terms_json=json.dumps(result.get("suspicious_terms", [])),
        legit_terms_json=json.dumps(result.get("legit_terms", [])),
        suspicious_spans_json=json.dumps(result.get("suspicious_spans", [])),
        obfuscation_cues_json=json.dumps(result.get("obfuscation_cues", [])),
        model_version=str(result.get("model_info", {}).get("version", settings.app_version)),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def to_summary_dict(rec: AnalysisRecord) -> Dict[str, Any]:
    urls = _safe_json_loads(rec.url_findings_json, [])
    inds = _safe_json_loads(rec.indicators_json, [])
    return {
        "id": rec.id,
        "created_at": rec.created_at,
        "message_hash": rec.message_hash,
        "message_preview": rec.message_preview,
        "storage_mode": rec.storage_mode,
        "message_length": rec.message_length,
        "prediction": rec.prediction,
        "is_scam": rec.is_scam,
        "scam_category": rec.scam_category,
        "ml_confidence": rec.ml_confidence,
        "risk_score": rec.risk_score,
        "risk_level": rec.risk_level,
        "url_count": len(urls),
        "indicator_count": len(inds),
    }


def to_detail_dict(rec: AnalysisRecord) -> Dict[str, Any]:
    return {
        "id": rec.id,
        "created_at": rec.created_at,
        "message_hash": rec.message_hash,
        "message_preview": rec.message_preview,
        "raw_message": rec.raw_message,
        "storage_mode": rec.storage_mode,
        "message_length": rec.message_length,
        "prediction": rec.prediction,
        "is_scam": rec.is_scam,
        "scam_category": rec.scam_category,
        "ml_confidence": rec.ml_confidence,
        "risk_score": rec.risk_score,
        "risk_level": rec.risk_level,
        "sub_scores": _safe_json_loads(rec.sub_scores_json, {}),
        "indicators": _safe_json_loads(rec.indicators_json, []),
        "url_findings": _safe_json_loads(rec.url_findings_json, []),
        "phone_indicators": _safe_json_loads(rec.phone_indicators_json, []),
        "explanations": _safe_json_loads(rec.explanations_json, {}),
        "safety_actions": _safe_json_loads(rec.safety_actions_json, []),
        "suspicious_terms": _safe_json_loads(rec.suspicious_terms_json, []),
        "legit_terms": _safe_json_loads(rec.legit_terms_json, []),
        "suspicious_spans": _safe_json_loads(rec.suspicious_spans_json, []),
        "obfuscation_cues": _safe_json_loads(rec.obfuscation_cues_json, []),
        "model_version": rec.model_version,
        "disclaimer": PREDICTION_DISCLAIMER,
    }


def list_history(
    db: Session,
    page: int = 1,
    page_size: int = 15,
    search: Optional[str] = None,
    verdict: Optional[str] = None,
    risk_level: Optional[str] = None,
) -> Dict[str, Any]:
    """Return paginated, filtered analysis records using parameterized ORM queries."""
    stmt = select(AnalysisRecord)

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                AnalysisRecord.message_preview.ilike(pattern),
                AnalysisRecord.scam_category.ilike(pattern),
                AnalysisRecord.message_hash.ilike(pattern),
            )
        )
    if verdict and verdict.strip().lower() in ("scam", "legitimate"):
        norm_verdict = "Scam" if verdict.strip().lower() == "scam" else "Legitimate"
        stmt = stmt.where(AnalysisRecord.prediction == norm_verdict)
    if risk_level and risk_level.strip().lower() in ("low", "medium", "high"):
        stmt = stmt.where(AnalysisRecord.risk_level == risk_level.strip().capitalize())

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = int(db.execute(count_stmt).scalar_one())

    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size
    rows = db.execute(
        stmt.order_by(desc(AnalysisRecord.created_at), desc(AnalysisRecord.id))
        .offset(offset)
        .limit(page_size)
    ).scalars().all()

    return {
        "items": [to_summary_dict(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


def get_history_record(db: Session, record_id: int) -> AnalysisRecord | None:
    return db.execute(select(AnalysisRecord).where(AnalysisRecord.id == record_id)).scalar_one_or_none()


def delete_history_record(db: Session, record_id: int) -> bool:
    rec = get_history_record(db, record_id)
    if rec is None:
        return False
    db.delete(rec)
    db.commit()
    return True


def compute_dashboard_stats(db: Session) -> Dict[str, Any]:
    """Aggregate real KPI, distribution, category, and volume metrics from SQLite."""
    settings = get_settings()
    rows = db.execute(
        select(AnalysisRecord).order_by(desc(AnalysisRecord.created_at), desc(AnalysisRecord.id))
    ).scalars().all()

    total = len(rows)
    scams = sum(1 for r in rows if r.prediction == "Scam")
    legit = total - scams
    high_risk = sum(1 for r in rows if r.risk_level == "High")
    avg_risk = round(sum(r.risk_score for r in rows) / total, 1) if total > 0 else 0.0
    detection_rate = round((scams / total) * 100.0, 1) if total > 0 else 0.0

    risk_dist = {"Low": 0, "Medium": 0, "High": 0}
    category_counter: Counter[str] = Counter()
    daily_buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "scam": 0, "legitimate": 0})

    for r in rows:
        risk_dist[r.risk_level] = risk_dist.get(r.risk_level, 0) + 1
        if r.scam_category:
            category_counter[r.scam_category] += 1
        date_str = r.created_at.strftime("%Y-%m-%d")
        daily_buckets[date_str]["total"] += 1
        if r.prediction == "Scam":
            daily_buckets[date_str]["scam"] += 1
        else:
            daily_buckets[date_str]["legitimate"] += 1

    daily_volume: List[Dict[str, Any]] = [
        {"date": d, **daily_buckets[d]}
        for d in sorted(daily_buckets.keys())[-14:]
    ]

    return {
        "total_analyzed": total,
        "scams_detected": scams,
        "legitimate_count": legit,
        "high_risk_count": high_risk,
        "detection_rate_pct": detection_rate,
        "avg_risk_score": avg_risk,
        "risk_distribution": risk_dist,
        "category_breakdown": dict(category_counter.most_common(10)),
        "daily_volume": daily_volume,
        "recent_activity": [to_summary_dict(r) for r in rows[:6]],
        "privacy_mode": "raw_opt_in" if settings.store_raw_messages else "redacted_hash_only",
    }
