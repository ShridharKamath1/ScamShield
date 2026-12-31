"""Tests for offline URL/phone heuristics, behavioral rules, and hybrid scoring."""

import socket
import urllib.request

import pytest

from backend.config import get_settings
from backend.ml_engine.risk_analyzer import (
    analyze_behavioral_indicators,
    analyze_urls_offline,
    compute_hybrid_risk_score,
    extract_phone_indicators,
)


def test_url_shortener_and_high_risk_tld():
    urls = analyze_urls_offline("Check https://bit.ly/3abc-pay and http://parcel-help.xyz/track")
    assert len(urls) == 2
    by_domain = {u["domain"]: u for u in urls}
    assert by_domain["bit.ly"]["is_shortener"] is True
    assert by_domain["bit.ly"]["severity_score"] >= 25
    assert by_domain["parcel-help.xyz"]["tld"] == "xyz"
    assert any("high-risk" in f.lower() for f in by_domain["parcel-help.xyz"]["flags"])


def test_raw_ip_and_non_standard_port():
    urls = analyze_urls_offline("Login urgently at http://192.168.45.12:8080/verify")
    assert len(urls) == 1
    u = urls[0]
    assert u["is_ip"] is True
    assert u["port"] == 8080
    assert u["risk_tag"] == "high"
    assert any("raw ip" in f.lower() for f in u["flags"])
    assert any("non-standard port" in f.lower() for f in u["flags"])


def test_punycode_and_lookalike_detection():
    urls = analyze_urls_offline("Verify at http://xn--pypal-4ve.com/login or https://paypal-restore.click/auth")
    assert len(urls) == 2
    puny = next(u for u in urls if u["is_punycode"])
    assert any("punycode" in f.lower() for f in puny["flags"])
    lookalike = next(u for u in urls if "paypal-restore" in u["domain"])
    assert any("paypal" in f.lower() for f in lookalike["flags"])
    assert lookalike["risk_tag"] == "high"


def test_allowlist_and_blocklist_config(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CUSTOM_ALLOWLIST_DOMAINS", "trusted-bank.org")
    monkeypatch.setenv("CUSTOM_BLOCKLIST_DOMAINS", "bad-phish.example.com")
    get_settings.cache_clear()
    try:
        urls = analyze_urls_offline("Safe: https://trusted-bank.org/login Bad: https://bad-phish.example.com/x")
        by_host = {u["host"]: u for u in urls}
        assert by_host["trusted-bank.org"]["is_allowlisted"] is True
        assert by_host["trusted-bank.org"]["severity_score"] == 0
        assert by_host["bad-phish.example.com"]["is_blocklisted"] is True
        assert by_host["bad-phish.example.com"]["severity_score"] >= 60
    finally:
        get_settings.cache_clear()


def test_zero_outbound_network_requests_guarantee(monkeypatch: pytest.MonkeyPatch):
    """Ensure analyze_urls_offline never resolves DNS or opens sockets/HTTP."""
    def _forbid(*args, **kwargs):
        raise AssertionError("Outbound network call attempted during offline URL analysis!")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid)
    monkeypatch.setattr(socket, "create_connection", _forbid)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid)

    findings = analyze_urls_offline("Visit http://definitely-do-not-fetch.xyz:9000/login and https://bit.ly/test")
    assert len(findings) == 2


def test_single_keyword_guardrail():
    msg = "Please let me know urgently if we should move the lunch meeting."
    beh = analyze_behavioral_indicators(msg)
    assert len(beh["indicators"]) == 1
    score = compute_hybrid_risk_score(
        ml_probability=0.10,
        ml_threshold=0.45,
        url_findings=[],
        behavioral_result=beh,
        phone_indicators=[],
    )
    assert score["risk_level"] != "High"
    assert score["risk_score"] <= 48.0
    assert any("single-keyword" in g.lower() for g in score["guardrails_applied"])


def test_protective_legit_otp_not_flagged_high():
    msg = "Your Chase Bank one-time passcode is 731409. Do not share this code with anyone. We will never ask you for it."
    beh = analyze_behavioral_indicators(msg)
    assert beh["has_protective_warning"] is True
    score = compute_hybrid_risk_score(
        ml_probability=0.22,
        ml_threshold=0.45,
        url_findings=[],
        behavioral_result=beh,
        phone_indicators=[],
    )
    assert score["risk_level"] == "Low"
    assert score["prediction"] == "Legitimate"


def test_otp_harvesting_scam_flagged_high():
    msg = "Security Alert: Share the 6-digit OTP sent to your phone with our agent immediately to block the attack."
    beh = analyze_behavioral_indicators(msg)
    cats = {i["category"] for i in beh["indicators"]}
    assert "otp_harvesting" in cats
    score = compute_hybrid_risk_score(
        ml_probability=0.65,
        ml_threshold=0.45,
        url_findings=[],
        behavioral_result=beh,
        phone_indicators=[],
    )
    assert score["risk_level"] == "High"
    assert score["prediction"] == "Scam"


def test_phone_extraction_skips_otp_code():
    phones = extract_phone_indicators("Your verification code is 482910. Call +1-800-555-0199 if needed.")
    digits = [p["digits_only"] for p in phones]
    assert "482910" not in digits
    assert any("8005550199" in d for d in digits)
