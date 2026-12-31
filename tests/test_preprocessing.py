"""Tests for adversarial text normalization and de-obfuscation utilities."""

from backend.ml_engine.preprocessing import (
    detect_obfuscation_cues,
    normalize_for_inspection,
    preprocess_text,
)


def test_strip_zero_width_and_invisible_chars():
    raw = "U\u200bR\u200bG\u200bE\u200bN\u200bT: Ver\u2060ify acc\ufeffount now"
    cleaned = preprocess_text(raw)
    assert "\u200b" not in cleaned
    assert "urgent" in cleaned
    assert "verify" in cleaned
    assert "account" in cleaned
    cues = detect_obfuscation_cues(raw)
    assert any("zero-width" in c.lower() for c in cues)


def test_cyrillic_homoglyph_normalization():
    # Uses Cyrillic р, а, ѕ, е lookalikes
    raw = "Your \u0440\u0430yp\u0430l account is \u0455uspended. V\u0435rify now."
    inspected = normalize_for_inspection(raw)
    assert "paypal" in inspected.lower()
    assert "suspended" in inspected.lower()
    assert "verify" in inspected.lower()
    cues = detect_obfuscation_cues(raw)
    assert any("homoglyph" in c.lower() for c in cues)


def test_spaced_and_punctuated_deobfuscation():
    raw = "B @ n k Alert: v-e-r-i-f-y your o t p immediately!"
    cleaned = preprocess_text(raw)
    assert "bank" in cleaned
    assert "verify" in cleaned
    assert "otp" in cleaned


def test_structured_entity_markers():
    raw = "Pay $25.50 at https://evil-example.xyz/login or call +1-800-555-0199. OTP is 482910."
    cleaned = preprocess_text(raw)
    assert "tokurl" in cleaned
    assert "tokmoney" in cleaned
    assert "tokphone" in cleaned
    assert "tokotpcode" in cleaned
    assert "evil-example" not in cleaned


def test_defanged_url_normalization():
    raw = "Visit hxxps://paypal-check[.]xyz/login for details"
    inspected = normalize_for_inspection(raw)
    assert "https://paypal-check.xyz/login" in inspected
    cues = detect_obfuscation_cues(raw)
    assert any("defanged" in c.lower() for c in cues)


def test_short_and_empty_messages():
    assert preprocess_text("") == ""
    assert preprocess_text("   ") == ""
    assert preprocess_text("Ok") == "ok"
    assert preprocess_text("Yes, see you at 5") != ""
