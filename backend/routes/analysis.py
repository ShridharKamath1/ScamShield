"""REST API endpoints for ScamShield."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database.session import get_db
from backend.ml_engine.predict import predictor
from backend.schemas.analysis import (
    AnalyzeRequest,
    AnalyzeResponse,
    DashboardStatsResponse,
    DeleteResponse,
    HealthResponse,
    HistoryDetailResponse,
    HistoryListResponse,
)
from backend.services.history_service import (
    compute_dashboard_stats,
    delete_history_record,
    get_history_record,
    list_history,
    save_analysis_record,
    to_detail_dict,
)

router = APIRouter(prefix="/api", tags=["ScamShield API"])


@router.get("/health", response_model=HealthResponse, summary="Service & model health check")
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    model_ok = predictor.loaded
    model_label = predictor.artifact.get("model_label") if predictor.artifact else None
    overall = "ok" if (db_ok and model_ok) else "degraded"
    msg = None
    if not model_ok:
        msg = predictor.load_error or "Model artifact not loaded."
    elif not db_ok:
        msg = "Database connectivity check failed."

    return HealthResponse(
        status=overall,
        model_loaded=model_ok,
        model_label=model_label,
        database_connected=db_ok,
        privacy_store_raw=settings.store_raw_messages,
        version=settings.app_version,
        message=msg,
    )


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze an SMS message for scam/smishing risk",
)
def analyze_sms(payload: AnalyzeRequest, db: Session = Depends(get_db)) -> AnalyzeResponse:
    settings = get_settings()
    if len(payload.message) > settings.max_message_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Message exceeds maximum allowed length of {settings.max_message_length} characters.",
        )

    if not predictor.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=predictor.load_error or "ML model is currently unavailable.",
        )

    result = predictor.analyze_message(payload.message)
    record = save_analysis_record(db, payload.message, result)

    return AnalyzeResponse(
        id=record.id,
        created_at=record.created_at,
        message_hash=record.message_hash,
        message_preview=record.message_preview,
        storage_mode=record.storage_mode,
        **result,
    )


@router.get("/history", response_model=HistoryListResponse, summary="List paginated analysis history")
def get_history(
    page: int = Query(default=1, ge=1, description="1-indexed page number"),
    page_size: int = Query(default=15, ge=1, le=100, description="Items per page"),
    search: Optional[str] = Query(default=None, max_length=120, description="Search preview, category, or SHA-256 hash"),
    verdict: Optional[str] = Query(default=None, description="Filter by 'scam' or 'legitimate'"),
    risk_level: Optional[str] = Query(default=None, description="Filter by 'Low', 'Medium', or 'High'"),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    data = list_history(
        db=db,
        page=page,
        page_size=page_size,
        search=search,
        verdict=verdict,
        risk_level=risk_level,
    )
    return HistoryListResponse(**data)


@router.get("/history/{record_id}", response_model=HistoryDetailResponse, summary="Get a single analysis record")
def get_history_item(record_id: int, db: Session = Depends(get_db)) -> HistoryDetailResponse:
    rec = get_history_record(db, record_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record {record_id} not found.",
        )
    return HistoryDetailResponse(**to_detail_dict(rec))


@router.delete("/history/{record_id}", response_model=DeleteResponse, summary="Delete an analysis record")
def delete_history_item(record_id: int, db: Session = Depends(get_db)) -> DeleteResponse:
    deleted = delete_history_record(db, record_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record {record_id} not found.",
        )
    return DeleteResponse(deleted=True, id=record_id)


@router.get("/dashboard/stats", response_model=DashboardStatsResponse, summary="Get dashboard KPIs and chart data")
def dashboard_stats(db: Session = Depends(get_db)) -> DashboardStatsResponse:
    stats = compute_dashboard_stats(db)
    return DashboardStatsResponse(**stats)


@router.get("/model/info", summary="Get ML model metadata and evaluation metrics")
def model_info() -> dict:
    return predictor.get_model_info()
