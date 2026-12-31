"""Singleton model loader and end-to-end SMS analysis orchestrator."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Optional

import joblib

from backend.config import get_settings
from backend.ml_engine.explainability import (
    build_separated_explanation,
    compute_local_attributions,
)
from backend.ml_engine.preprocessing import (
    normalize_for_inspection,
    preprocess_text,
)
from backend.ml_engine.risk_analyzer import (
    analyze_behavioral_indicators,
    analyze_urls_offline,
    build_safety_actions,
    classify_scam_category,
    compute_hybrid_risk_score,
    extract_phone_indicators,
)

logger = logging.getLogger(__name__)

PREDICTION_DISCLAIMER = (
    "ScamShield predictions are probabilistic risk signals combining machine learning "
    "with offline heuristics. They are not guarantees of safety or proof of fraud. "
    "Always verify urgent financial, account, or OTP requests through official channels."
)


class ScamShieldPredictor:
    """Thread-safe singleton predictor loaded once during API startup lifespan."""

    def __init__(self) -> None:
        self.artifact: Optional[Dict[str, Any]] = None
        self.metadata: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        self.loaded: bool = False
        self.load_error: Optional[str] = None

    def load(self, force: bool = False) -> bool:
        """Load trained Joblib artifact, metadata JSON, and evaluation metrics JSON."""
        if self.loaded and not force:
            return True

        settings = get_settings()
        model_path = settings.resolve_path(settings.model_path)
        metadata_path = settings.resolve_path(settings.metadata_path)
        metrics_path = settings.resolve_path(settings.metrics_path)

        if not model_path.exists():
            self.loaded = False
            self.load_error = (
                f"Model artifact not found at {model_path}. "
                "Run `python -m backend.ml_engine.train --augment` to generate it."
            )
            logger.warning(self.load_error)
            return False

        try:
            self.artifact = joblib.load(model_path)
            if metadata_path.exists():
                self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metrics_path.exists():
                self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.loaded = True
            self.load_error = None
            logger.info(
                "Loaded ScamShield model '%s' (threshold=%.4f) from %s",
                self.artifact.get("model_label", "unknown"),
                self.artifact.get("threshold", 0.5),
                model_path,
            )
            return True
        except Exception as exc:
            self.loaded = False
            self.load_error = f"Failed to load model artifact: {exc}"
            logger.exception(self.load_error)
            return False

    def ensure_loaded(self) -> None:
        if not self.loaded:
            raise RuntimeError(self.load_error or "ML model is not loaded.")

    def analyze_message(self, raw_message: str) -> Dict[str, Any]:
        """Run full de-obfuscation, ML inference, offline risk analysis, and attribution."""
        self.ensure_loaded()
        assert self.artifact is not None

        t0 = time.perf_counter()
        pipeline = self.artifact["pipeline"]
        threshold = float(self.artifact.get("threshold", 0.5))

        # 1. Normalized views
        inspection_text = normalize_for_inspection(raw_message)
        ml_normalized_text = preprocess_text(raw_message)

        # 2. ML probability prediction (strictly offline, no network)
        probs = pipeline.predict_proba([raw_message])[0]
        scam_probability = float(probs[1])
        legit_probability = float(probs[0])

        # 3. Deterministic offline risk analysis
        url_findings = analyze_urls_offline(raw_message, inspection_text=inspection_text)
        phone_indicators = extract_phone_indicators(raw_message)
        behavioral = analyze_behavioral_indicators(raw_message, inspection_text=inspection_text)

        # 4. Hybrid risk score combining ML + heuristics
        scoring = compute_hybrid_risk_score(
            ml_probability=scam_probability,
            ml_threshold=threshold,
            url_findings=url_findings,
            behavioral_result=behavioral,
            phone_indicators=phone_indicators,
        )

        # 5. Category tag (only when flagged or elevated)
        category = classify_scam_category(
            is_flagged=scoring["is_scam"],
            indicators=behavioral["indicators"],
            url_findings=url_findings,
            raw_text=inspection_text,
        )

        # 6. Local ML feature attribution & separated explanations
        ml_attribution = compute_local_attributions(pipeline, raw_message, top_k=8)
        explanations = build_separated_explanation(
            ml_probability=scam_probability,
            ml_threshold=threshold,
            ml_attribution=ml_attribution,
            url_findings=url_findings,
            behavioral_result=behavioral,
            phone_indicators=phone_indicators,
            scoring_result=scoring,
        )

        # 7. Actionable safety recommendations
        safety_actions = build_safety_actions(scoring["risk_level"], category, url_findings)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "prediction": scoring["prediction"],
            "is_scam": scoring["is_scam"],
            "scam_category": category,
            "ml_confidence": round(scam_probability, 4),
            "legitimate_probability": round(legit_probability, 4),
            "risk_score": scoring["risk_score"],
            "risk_level": scoring["risk_level"],
            "sub_scores": scoring["sub_scores"],
            "scoring_details": {
                "formula": scoring["formula"],
                "weights": scoring["weights"],
                "ml_threshold": scoring["ml_threshold"],
                "ml_flagged_at_threshold": scoring["ml_flagged_at_threshold"],
                "guardrails_applied": scoring["guardrails_applied"],
            },
            "suspicious_terms": ml_attribution["scam_pushing_terms"],
            "legit_terms": ml_attribution["legit_pushing_terms"],
            "ml_attribution": ml_attribution,
            "suspicious_spans": behavioral["suspicious_spans"],
            "indicators": behavioral["indicators"],
            "url_findings": url_findings,
            "phone_indicators": phone_indicators,
            "obfuscation_cues": behavioral["obfuscation_cues"],
            "explanations": explanations,
            "safety_actions": safety_actions,
            "normalized_preview": ml_normalized_text[:280],
            "model_info": {
                "model_key": self.artifact.get("model_key"),
                "model_label": self.artifact.get("model_label"),
                "version": self.artifact.get("version"),
                "threshold": threshold,
            },
            "processing_time_ms": elapsed_ms,
            "disclaimer": PREDICTION_DISCLAIMER,
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata and full evaluation report for API/UI dashboards."""
        return {
            "loaded": self.loaded,
            "load_error": self.load_error,
            "metadata": self.metadata,
            "evaluation": self.metrics,
        }


predictor = ScamShieldPredictor()
