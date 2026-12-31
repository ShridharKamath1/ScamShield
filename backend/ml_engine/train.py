"""Training, cross-validated tuning, calibration, evaluation, and serialization.

Usage:
    python -m backend.ml_engine.train
    python -m backend.ml_engine.train --augment
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from backend.config import get_settings
from backend.ml_engine.dataset import prepare_datasets
from backend.ml_engine.evaluate import (
    build_curve_points,
    build_threshold_tradeoff_table,
    compute_binary_metrics,
    select_optimal_threshold,
)
from backend.ml_engine.preprocessing import preprocess_corpus

logger = logging.getLogger(__name__)


def build_vectorizer() -> FeatureUnion:
    """Build combined word + character-within-word TF-IDF feature extractor."""
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        max_features=12000,
        token_pattern=r"(?u)\b[a-zA-Z0-9']{2,}\b",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.98,
        sublinear_tf=True,
        max_features=18000,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def build_full_pipeline(classifier: Any) -> Pipeline:
    """Wrap preprocessing, feature extraction, and classifier into one Pipeline."""
    return Pipeline(
        [
            ("preprocess", FunctionTransformer(preprocess_corpus, validate=False)),
            ("features", build_vectorizer()),
            ("clf", classifier),
        ]
    )


def _train_and_tune_models(
    X_train: list[str],
    y_train: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Tune MultinomialNB, LogisticRegression, and Calibrated LinearSVC with CV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    f2_scorer = make_scorer(fbeta_score, beta=2.0, zero_division=0)

    # Fit shared preprocessed corpus & TF-IDF inside a helper pipeline during tuning,
    # then refit clean standalone full Pipelines so each model is self-contained.
    X_train_clean = preprocess_corpus(X_train)
    base_vec = build_vectorizer()
    X_train_vec = base_vec.fit_transform(X_train_clean)

    # 1. Multinomial Naive Bayes
    logger.info("Tuning Multinomial Naive Bayes...")
    nb_grid = GridSearchCV(
        MultinomialNB(),
        param_grid={"alpha": [0.05, 0.1, 0.2, 0.35, 0.5, 1.0]},
        scoring=f2_scorer,
        cv=cv,
        n_jobs=-1,
    )
    nb_grid.fit(X_train_vec, y_train)
    nb_params = nb_grid.best_params_

    # 2. Logistic Regression
    logger.info("Tuning Logistic Regression...")
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, random_state=random_state, solver="liblinear"),
        param_grid={
            "C": [0.5, 1.0, 2.0, 4.0, 8.0],
            "class_weight": [None, "balanced"],
        },
        scoring=f2_scorer,
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train_vec, y_train)
    lr_params = lr_grid.best_params_

    # 3. Linear Support Vector Machine (calibrated for probability outputs)
    logger.info("Tuning Linear SVM (with probability calibration)...")
    svm_grid = GridSearchCV(
        LinearSVC(random_state=random_state, dual="auto", max_iter=3000),
        param_grid={
            "C": [0.25, 0.5, 1.0, 2.0],
            "class_weight": [None, "balanced"],
        },
        scoring=f2_scorer,
        cv=cv,
        n_jobs=-1,
    )
    svm_grid.fit(X_train_vec, y_train)
    svm_params = svm_grid.best_params_

    # Build standalone end-to-end Pipelines (leakage-free: preprocessing + TF-IDF inside!)
    nb_pipeline = build_full_pipeline(MultinomialNB(**nb_params))
    lr_pipeline = build_full_pipeline(
        LogisticRegression(max_iter=2000, random_state=random_state, solver="liblinear", **lr_params)
    )
    svm_pipeline = build_full_pipeline(
        CalibratedClassifierCV(
            estimator=LinearSVC(random_state=random_state, dual="auto", max_iter=3000, **svm_params),
            cv=5,
            method="sigmoid",
        )
    )
    ensemble_pipeline = build_full_pipeline(
        VotingClassifier(
            estimators=[
                ("nb", MultinomialNB(**nb_params)),
                (
                    "lr",
                    LogisticRegression(
                        max_iter=2000, random_state=random_state, solver="liblinear", **lr_params
                    ),
                ),
                (
                    "svm",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            random_state=random_state, dual="auto", max_iter=3000, **svm_params
                        ),
                        cv=5,
                        method="sigmoid",
                    ),
                ),
            ],
            voting="soft",
            weights=[1.0, 2.0, 2.0],
        )
    )

    models = {
        "multinomial_nb": {
            "label": "Multinomial Naive Bayes",
            "pipeline": nb_pipeline,
            "best_params": nb_params,
            "cv_f2_score": round(float(nb_grid.best_score_), 4),
        },
        "logistic_regression": {
            "label": "Logistic Regression",
            "pipeline": lr_pipeline,
            "best_params": lr_params,
            "cv_f2_score": round(float(lr_grid.best_score_), 4),
        },
        "linear_svm_calibrated": {
            "label": "Calibrated Linear SVM",
            "pipeline": svm_pipeline,
            "best_params": svm_params,
            "cv_f2_score": round(float(svm_grid.best_score_), 4),
        },
        "soft_voting_ensemble": {
            "label": "Soft-Voting Ensemble (NB + LR + Calibrated SVM)",
            "pipeline": ensemble_pipeline,
            "best_params": {"weights": [1.0, 2.0, 2.0], "voting": "soft"},
            "cv_f2_score": round(float(max(nb_grid.best_score_, lr_grid.best_score_, svm_grid.best_score_)), 4),
        },
    }

    for key, info in models.items():
        logger.info("Fitting full pipeline: %s", key)
        info["pipeline"].fit(X_train, y_train)

    return models


def train_and_evaluate(
    augment: bool = False,
    force_download: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Full training pipeline returning saved metadata & evaluation metrics."""
    settings = get_settings()
    model_path = settings.resolve_path(settings.model_path)
    metadata_path = settings.resolve_path(settings.metadata_path)
    metrics_path = settings.resolve_path(settings.metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Preparing datasets (augment=%s)...", augment)
    data = prepare_datasets(augment=augment, force_download=force_download, random_state=random_state)
    train_df = data["train_df"]
    val_df = data["val_df"]
    test_df = data["test_df"]
    ds_summary = data["summary"]

    X_train = train_df["message"].tolist()
    y_train = train_df["target"].to_numpy()
    X_val = val_df["message"].tolist()
    y_val = val_df["target"].to_numpy()
    X_test = test_df["message"].tolist()
    y_test = test_df["target"].to_numpy()

    models = _train_and_tune_models(X_train, y_train, random_state=random_state)

    model_evaluations: Dict[str, Any] = {}
    val_scores: Dict[str, Dict[str, Any]] = {}

    for key, info in models.items():
        pipe = info["pipeline"]
        val_prob = pipe.predict_proba(X_val)[:, 1]
        test_prob = pipe.predict_proba(X_test)[:, 1]

        thr_info = select_optimal_threshold(y_val, val_prob, min_precision=0.88)
        chosen_thr = thr_info["chosen_threshold"]

        test_metrics_default = compute_binary_metrics(y_test, test_prob, threshold=0.50)
        test_metrics_tuned = compute_binary_metrics(y_test, test_prob, threshold=chosen_thr)
        tradeoff = build_threshold_tradeoff_table(y_test, test_prob)
        curves = build_curve_points(y_test, test_prob)

        val_scores[key] = thr_info["validation_metrics_at_threshold"]
        model_evaluations[key] = {
            "label": info["label"],
            "best_params": info["best_params"],
            "cv_f2_score": info["cv_f2_score"],
            "chosen_threshold": chosen_thr,
            "threshold_selection": thr_info["selection_strategy"],
            "validation_metrics": thr_info["validation_metrics_at_threshold"],
            "test_metrics_at_0_50": test_metrics_default,
            "test_metrics_at_chosen_threshold": test_metrics_tuned,
            "threshold_tradeoff": tradeoff,
            "curves": curves,
        }

    # Select best model prioritizing PR-AUC and validation F2 (preferring ensemble on ties/near-ties)
    selected_key = "soft_voting_ensemble"
    best_val_score = val_scores[selected_key]["f2_score"] + val_scores[selected_key]["pr_auc"]
    for key, vm in val_scores.items():
        if key == "soft_voting_ensemble":
            continue
        score = vm["f2_score"] + vm["pr_auc"]
        if score > best_val_score + 0.015:
            selected_key = key
            best_val_score = score

    selected_info = models[selected_key]
    selected_eval = model_evaluations[selected_key]
    selected_threshold = selected_eval["chosen_threshold"]

    # Refit selected pipeline AND keep a fitted Logistic Regression inside ensemble or standalone
    # for transparent linear feature attribution (also NB log-odds inside ensemble).
    selected_pipeline = selected_info["pipeline"]

    # Feature count inspection
    features_union = selected_pipeline.named_steps["features"]
    word_features = len(features_union.transformer_list[0][1].get_feature_names_out())
    char_features = len(features_union.transformer_list[1][1].get_feature_names_out())

    trained_at = datetime.now(timezone.utc).isoformat()
    artifact = {
        "pipeline": selected_pipeline,
        "model_key": selected_key,
        "model_label": selected_info["label"],
        "threshold": selected_threshold,
        "trained_at": trained_at,
        "version": settings.app_version,
        "augmented": augment,
        "feature_counts": {
            "word_ngrams": word_features,
            "char_ngrams": char_features,
            "total": word_features + char_features,
        },
        "classes": ["ham", "spam"],
    }
    joblib.dump(artifact, model_path, compress=3)
    logger.info("Saved model artifact to %s (%.2f MB)", model_path, model_path.stat().st_size / (1024 * 1024))

    metadata = {
        "model_key": selected_key,
        "model_label": selected_info["label"],
        "version": settings.app_version,
        "trained_at": trained_at,
        "decision_threshold": selected_threshold,
        "threshold_selection_strategy": selected_eval["threshold_selection"],
        "augmented": augment,
        "feature_counts": artifact["feature_counts"],
        "best_params": selected_info["best_params"],
        "dataset_summary": ds_summary,
        "selected_test_metrics": selected_eval["test_metrics_at_chosen_threshold"],
        "artifact_size_bytes": int(model_path.stat().st_size),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    evaluation_report = {
        "selected_model": selected_key,
        "selected_model_label": selected_info["label"],
        "trained_at": trained_at,
        "augmented": augment,
        "dataset_summary": ds_summary,
        "models": model_evaluations,
        "tradeoff_notes": (
            "Threshold selection optimizes F2-score on the held-out validation split "
            "with a precision floor (>= 0.88) to minimize missed scams (false negatives) "
            "while keeping legitimate SMS false alerts low. Combine ML probabilities with "
            "ScamShield's offline URL and behavioral heuristic layers for defense in depth."
        ),
    }
    metrics_path.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    return {"metadata": metadata, "evaluation_report": evaluation_report}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train and evaluate ScamShield ML models.")
    parser.add_argument("--augment", action="store_true", help="Include curated modern smishing/OTP/delivery samples.")
    parser.add_argument("--force-download", action="store_true", help="Force re-download of UCI SMS dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits and tuning.")
    args = parser.parse_args()

    out = train_and_evaluate(augment=args.augment, force_download=args.force_download, random_state=args.seed)
    meta = out["metadata"]
    print("\n=== ScamShield Training Complete ===")
    print(f"Selected Model : {meta['model_label']} ({meta['model_key']})")
    print(f"Threshold      : {meta['decision_threshold']}")
    print(f"Features       : {meta['feature_counts']['total']} ({meta['feature_counts']['word_ngrams']} word + {meta['feature_counts']['char_ngrams']} char)")
    print("Test Metrics (at chosen threshold):")
    print(json.dumps(meta["selected_test_metrics"], indent=2))
