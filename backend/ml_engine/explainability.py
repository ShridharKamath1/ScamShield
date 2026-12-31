"""Local ML feature attribution and structured explanation builder.

Computes genuine token/n-gram contributions from the fitted linear/Naive Bayes
estimators inside the Scikit-learn Pipeline. Clearly separates ML attribution
from deterministic heuristic/URL risk findings and never fabricates weights.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from backend.ml_engine.preprocessing import preprocess_text


def _get_feature_names(features_step: FeatureUnion) -> Tuple[np.ndarray, int]:
    """Return concatenated feature names (word + char) and index where char begins."""
    word_vec = features_step.transformer_list[0][1]
    char_vec = features_step.transformer_list[1][1]
    word_names = word_vec.get_feature_names_out()
    char_names = char_vec.get_feature_names_out()
    all_names = np.concatenate([word_names, char_names])
    return all_names, len(word_names)


def _extract_attribution_estimators(clf: Any) -> Tuple[LogisticRegression | None, MultinomialNB | None]:
    """Locate fitted linear / Naive Bayes estimators inside VotingClassifier or standalone."""
    if isinstance(clf, LogisticRegression):
        return clf, None
    if isinstance(clf, MultinomialNB):
        return None, clf
    if isinstance(clf, VotingClassifier) and hasattr(clf, "named_estimators_"):
        lr_est = clf.named_estimators_.get("lr")
        nb_est = clf.named_estimators_.get("nb")
        return (
            lr_est if isinstance(lr_est, LogisticRegression) else None,
            nb_est if isinstance(nb_est, MultinomialNB) else None,
        )
    return None, None


def _clean_feature_display(raw_name: str, is_char: bool) -> str:
    label_map = {
        "tokurl": "[URL]",
        "tokphone": "[PHONE]",
        "tokmoney": "[MONEY]",
        "tokemail": "[EMAIL]",
        "tokotpcode": "[OTP_CODE]",
        "toknum": "[NUMBER]",
        "tokexclaim": "[!]",
        "tokcaps": "[ALL_CAPS]",
    }
    if not is_char:
        parts = raw_name.split()
        mapped = [label_map.get(p, p) for p in parts]
        return " ".join(mapped)
    return raw_name.strip()


def compute_local_attributions(
    pipeline: Pipeline,
    raw_text: str,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Compute top scam-pushing and legit-pushing n-gram attributions for one SMS."""
    clean_text = preprocess_text(raw_text)
    if not clean_text:
        return {
            "source_estimator": "none",
            "method": "No usable tokens extracted after normalization",
            "scam_pushing_terms": [],
            "legit_pushing_terms": [],
            "note": "Empty normalized text produced no feature attributions.",
        }

    features_step: FeatureUnion = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    x_vec = features_step.transform([clean_text])
    feature_names, char_offset = _get_feature_names(features_step)

    lr_est, nb_est = _extract_attribution_estimators(clf)
    nonzero_indices = x_vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return {
            "source_estimator": "none",
            "method": "No known vocabulary n-grams matched",
            "scam_pushing_terms": [],
            "legit_pushing_terms": [],
            "note": "Input tokens were out-of-vocabulary for the fitted TF-IDF model.",
        }

    data_vals = x_vec[0, nonzero_indices].toarray().ravel()

    if lr_est is not None:
        coef = lr_est.coef_.ravel()
        contribs = data_vals * coef[nonzero_indices]
        source = "Logistic Regression (ensemble linear member)" if isinstance(clf, VotingClassifier) else "Logistic Regression"
        method = "Local TF-IDF weight × learned linear coefficient (log-odds contribution)"
    elif nb_est is not None:
        log_ratio = nb_est.feature_log_prob_[1] - nb_est.feature_log_prob_[0]
        contribs = data_vals * log_ratio[nonzero_indices]
        source = "Multinomial Naive Bayes (ensemble member)" if isinstance(clf, VotingClassifier) else "Multinomial Naive Bayes"
        method = "Local TF-IDF weight × class log-likelihood ratio (spam vs. ham)"
    else:
        return {
            "source_estimator": type(clf).__name__,
            "method": "Unavailable",
            "scam_pushing_terms": [],
            "legit_pushing_terms": [],
            "note": "Fitted estimator does not expose linear or log-likelihood feature weights.",
        }

    # Prefer interpretable word n-grams first; keep top unique display terms
    word_items: List[Dict[str, Any]] = []
    char_items: List[Dict[str, Any]] = []

    for idx, val in zip(nonzero_indices, contribs):
        if abs(float(val)) < 1e-4:
            continue
        is_char = int(idx) >= char_offset
        display = _clean_feature_display(str(feature_names[idx]), is_char)
        if not display or len(display) < 2:
            continue
        entry = {
            "term": display,
            "raw_feature": str(feature_names[idx]),
            "feature_type": "char_ngram" if is_char else "word_ngram",
            "contribution": round(float(val), 4),
            "direction": "scam" if val > 0 else "legitimate",
        }
        if is_char:
            char_items.append(entry)
        else:
            word_items.append(entry)

    # Sort word n-grams first for human clarity; fall back to char n-grams if scarce
    def _pick_top(positive: bool) -> List[Dict[str, Any]]:
        filt_w = [e for e in word_items if (e["contribution"] > 0 if positive else e["contribution"] < 0)]
        filt_c = [e for e in char_items if (e["contribution"] > 0 if positive else e["contribution"] < 0)]
        filt_w.sort(key=lambda e: e["contribution"], reverse=positive)
        filt_c.sort(key=lambda e: e["contribution"], reverse=positive)

        selected: List[Dict[str, Any]] = []
        seen_terms = set()
        for item in filt_w:
            if item["term"] not in seen_terms:
                selected.append(item)
                seen_terms.add(item["term"])
            if len(selected) >= top_k:
                break
        if len(selected) < max(3, top_k // 2):
            for item in filt_c:
                if item["term"] not in seen_terms:
                    selected.append(item)
                    seen_terms.add(item["term"])
                if len(selected) >= top_k:
                    break
        return selected

    return {
        "source_estimator": source,
        "method": method,
        "scam_pushing_terms": _pick_top(positive=True),
        "legit_pushing_terms": _pick_top(positive=False),
        "note": (
            "Feature weights reflect statistical correlations learned from the training dataset, "
            "not mathematical proof of fraud. Always weigh ML attributions alongside heuristic URL "
            "and behavioral indicators."
        ),
    }


def build_separated_explanation(
    ml_probability: float,
    ml_threshold: float,
    ml_attribution: Dict[str, Any],
    url_findings: List[Dict[str, Any]],
    behavioral_result: Dict[str, Any],
    phone_indicators: List[Dict[str, Any]],
    scoring_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Build clean, auditable explanation strictly separating ML vs. heuristic signals."""
    ml_reasons: List[str] = [
        f"Calibrated ML ensemble estimated a {ml_probability * 100:.1f}% scam probability "
        f"(decision threshold: {ml_threshold * 100:.1f}%)."
    ]
    top_scam = ml_attribution.get("scam_pushing_terms", [])[:4]
    top_legit = ml_attribution.get("legit_pushing_terms", [])[:3]
    if top_scam:
        terms_str = ", ".join(f"'{t['term']}'" for t in top_scam)
        ml_reasons.append(f"Top terms pushing toward scam: {terms_str}.")
    if top_legit:
        terms_str = ", ".join(f"'{t['term']}'" for t in top_legit)
        ml_reasons.append(f"Top terms pushing toward legitimate: {terms_str}.")

    heuristic_reasons: List[str] = []
    for ind in behavioral_result.get("indicators", []):
        sample = ", ".join(f"'{m}'" for m in ind["matches"][:3])
        heuristic_reasons.append(f"{ind['label']}: {ind['reason']} (matched: {sample})")
    for url in url_findings:
        if url["flags"]:
            heuristic_reasons.append(f"URL '{url['domain']}': {'; '.join(url['flags'])}")
    for ph in phone_indicators:
        if ph["flag_level"] in ("high", "medium"):
            heuristic_reasons.append(f"Phone '{ph['number']}': {'; '.join(ph['notes'])}")
    if behavioral_result.get("has_protective_warning"):
        heuristic_reasons.append(
            f"Protective benign cue detected ('{behavioral_result.get('protective_phrase')}'), typical of genuine 2FA notifications."
        )
    for guard in scoring_result.get("guardrails_applied", []):
        heuristic_reasons.append(f"Guardrail: {guard}")

    if not heuristic_reasons:
        heuristic_reasons.append("No suspicious URL, phone, obfuscation, or social-engineering rules triggered.")

    return {
        "ml_summary": ml_reasons,
        "heuristic_summary": heuristic_reasons,
        "summary_headline": (
            f"Classified as {scoring_result['prediction']} ({scoring_result['risk_level']} Risk, "
            f"score {scoring_result['risk_score']:.1f}/100) by combining "
            f"{ml_probability * 100:.1f}% ML probability with "
            f"{scoring_result['sub_scores']['heuristic_score']:.1f}/100 offline heuristic risk."
        ),
    }
