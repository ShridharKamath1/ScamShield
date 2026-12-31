"""Offline, non-executing URL/sender analysis, behavioral heuristics, and deterministic risk scoring.

Security guarantee: This module performs ZERO outbound HTTP requests, DNS queries,
socket connections, or HTML rendering. All URL and domain checks are purely lexical.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Any, Dict, List, Set, Tuple
from urllib.parse import urlparse

from backend.config import get_settings
from backend.ml_engine.preprocessing import (
    PHONE_RE,
    URL_RE,
    detect_obfuscation_cues,
    normalize_for_inspection,
    strip_invisible_and_normalize_unicode,
)

# Known URL shortener services frequently abused in smishing
URL_SHORTENERS: Set[str] = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rb.gy", "tiny.cc", "shorturl.at", "cutt.ly", "rebrand.ly", "lnkd.in",
    "s.id", "clck.ru", "v.gd", "trib.al", "bl.ink", "shrtco.de", "bit.do",
    "u.to", "t.ly", "dub.sh", "short.io", "urlz.fr",
}

# TLDs disproportionately associated with disposable smishing campaigns
HIGH_RISK_TLDS: Set[str] = {
    "xyz", "top", "click", "cyou", "sbs", "cfd", "icu", "vip", "buzz", "lat",
    "rest", "tk", "ml", "ga", "cf", "gq", "work", "support", "zip", "mov",
    "live", "shop", "online", "site", "website", "link", "club", "loan", "win",
    "claim", "review", "quest", "cam", "monster", "beauty", "hair",
}

# Default official brand domains used ONLY for offline lookalike/typosquatting detection
PROTECTED_BRANDS: Dict[str, List[str]] = {
    "paypal": ["paypal.com"],
    "amazon": ["amazon.com", "amazon.in", "amazon.co.uk", "amazon.ca"],
    "apple": ["apple.com", "icloud.com"],
    "microsoft": ["microsoft.com", "live.com", "outlook.com"],
    "google": ["google.com", "gmail.com"],
    "chase": ["chase.com"],
    "wellsfargo": ["wellsfargo.com"],
    "bankofamerica": ["bankofamerica.com"],
    "citibank": ["citi.com", "citibank.com"],
    "hdfc": ["hdfcbank.com"],
    "sbi": ["onlinesbi.sbi", "sbi.co.in"],
    "icici": ["icicibank.com"],
    "axisbank": ["axisbank.com"],
    "usps": ["usps.com"],
    "ups": ["ups.com"],
    "fedex": ["fedex.com"],
    "dhl": ["dhl.com"],
    "royalmail": ["royalmail.com"],
    "evri": ["evri.com"],
    "indiapost": ["indiapost.gov.in"],
    "netflix": ["netflix.com"],
    "whatsapp": ["whatsapp.com"],
    "telegram": ["telegram.org"],
    "irs": ["irs.gov"],
    "hmrc": ["gov.uk"],
    "ezpass": ["e-zpassiag.com", "ezpassny.com", "ezpassnj.com"],
    "fastag": ["ihmcl.co.in", "npci.org.in"],
    "verizon": ["verizon.com"],
    "tmobile": ["t-mobile.com"],
}

# Suspicious domain keywords often paired in phishing subdomains/paths
PHISHING_DOMAIN_KEYWORDS = (
    "login", "verify", "secure", "update", "account", "unlock", "restore",
    "confirm", "kyc", "refund", "redelivery", "parcel", "billing", "toll",
    "claim", "bonus", "gift", "prize", "auth", "wallet", "suspend", "alert",
    "unblock", "pan", "tax", "customs", "airdrop", "signin", "password",
)

# Behavioral & linguistic rules (category, label, severity_points, regex, reason)
BEHAVIORAL_RULES: List[Tuple[str, str, int, re.Pattern[str], str]] = [
    (
        "urgency",
        "Urgency / Deadline Pressure",
        18,
        re.compile(
            r"(?i)\b(urgent(?:ly)?|immediately|right away|asap|final notice|last warning|"
            r"expires?\s+(?:today|tonight|soon|in\s+\d+\s*(?:hrs?|hours?|mins?|minutes?))|"
            r"within\s+\d+\s*(?:hrs?|hours?|mins?|minutes?|days?)|before\s+(?:midnight|\d{1,2}\s*(?:am|pm))|"
            r"act now|limited time|time[- ]sensitive|do not delay|today only|last chance)\b"
        ),
        "Creates artificial time pressure to rush the recipient into acting without verifying.",
    ),
    (
        "account_threat",
        "Account Suspension / Threat",
        24,
        re.compile(
            r"(?i)\b(account\s+(?:has been|will be|is)\s+(?:suspended|locked|blocked|frozen|deactivated|closed|terminated|deleted|restricted|compromised)|"
            r"card\s+(?:is|has been|will be)\s+(?:blocked|frozen|locked|suspended)|"
            r"sim\s+(?:card\s+)?(?:will be|is)\s+(?:blocked|deactivated|suspended)|"
            r"electricity\s+(?:connection\s+)?will\s+be\s+disconnected|"
            r"legal action|arrest warrant|penalty|late fee|unusual\s+(?:sign[- ]?in|login|activity)|"
            r"suspicious\s+(?:sign[- ]?in|login|activity|transaction)|unauthorized\s+(?:access|debit|transfer|charge|password))\b"
        ),
        "Threatens account closure, service disconnection, legal action, or unauthorized activity.",
    ),
    (
        "otp_harvesting",
        "OTP / MFA Harvesting Request",
        36,
        re.compile(
            r"(?i)\b(?:share|send(?:\s+back)?|forward|read\s+back|reply\s+(?:with|immediately\s+with)|"
            r"text\s+(?:it\s+)?back|provide|give(?:\s+us)?|enter|tell\s+us|keep\s+your)\b"
            r"[^.\n]{0,45}\b(?:otp|one[- ]time\s+(?:passcode|password|pin)|verification\s+code|"
            r"registration\s+code|mfa\s+code|2fa\s+code|\d[- ]digit\s+(?:code|otp|pin)|security\s+code|pin|cvv|passcode)\b"
            r"|\b(?:accidentally\s+sent\s+(?:my|a)\s+.*code|please\s+forward\s+that\s+\d[- ]?digit)\b"
        ),
        "Asks the user to disclose or forward a one-time passcode (OTP), PIN, or MFA code.",
    ),
    (
        "credential_kyc",
        "Credential / KYC Harvesting",
        28,
        re.compile(
            r"(?i)\b(update\s+(?:your\s+)?(?:kyc|pan|details|address|billing|payment|bank)|"
            r"verify\s+(?:your\s+)?(?:identity|account|card|details|pan|ssn|email|bank|ownership)|"
            r"confirm\s+(?:your\s+)?(?:password|card|identity|home address|zip code|bank details|details)|"
            r"submit\s+(?:your\s+)?(?:bank|card|tax|ssn|pan|details)|"
            r"re[- ]?activate\s+(?:your\s+)?(?:account|card|sim)|"
            r"aadhaar|social security|ssn|netbanking\s+kyc|upi\s+pin|enter\s+(?:your\s+)?(?:work\s+)?(?:email\s+)?password)\b"
        ),
        "Requests sensitive identity, KYC, banking, or credential information.",
    ),
    (
        "prize_refund_lure",
        "Prize / Lottery / Financial Lure",
        24,
        re.compile(
            r"(?i)\b(congratulations!?|you(?:'ve|\s+have)?\s+won|lucky\s+draw|lottery|jackpot|"
            r"gift\s+card|free\s+(?:iphone|gift|year|bonus|cash|prize|loan)|claim\s+(?:now|your|free|bonus|prize)|"
            r"selected\s+(?:for|as)\s+(?:a|an|the)?\s*(?:winner|reward|instant\s+personal\s+loan|cash)|"
            r"earn\s+[$£€₹]?\s?\d[\d,]*(?:\s*[-–]\s*[$£€₹]?\s?\d[\d,]*)?\s*(?:daily|per\s+day|weekly)|"
            r"work\s+from\s+home\s+part[- ]time|crypto\s+bonus|airdrop|0%\s*apr|zero\s+credit\s+check|"
            r"tax\s+refund|eligible\s+for\s+a\s+.*refund|reward\s+points?\s+(?:worth|expire)|redeem\s+cash)\b"
        ),
        "Uses prizes, high-return job offers, crypto bonuses, or unexpected refunds as bait.",
    ),
    (
        "payment_parcel_demand",
        "Payment / Toll / Parcel Demand",
        24,
        re.compile(
            r"(?i)\b(unpaid\s+(?:shipping|customs|toll|fee|balance|bill)|"
            r"customs\s+(?:fee|clearance)|redelivery(?:\s+fee)?|"
            r"(?:package|parcel|shipment|order)\s+(?:could\s+not\s+be\s+delivered|on\s+hold|held\s+at|detained|failed|waiting\s+at)|"
            r"delivery\s+failed|missed\s+parcel|incomplete\s+address|missing\s+house\s+number|"
            r"processing\s+fee|gas\s+fee|pay\s+(?:immediately|now|today|rs\.?|inr|usd|gbp|[$£€₹])|"
            r"wire\s+transfer|apple\s+gift\s+cards?|buy\s+\d+\s+.*gift\s+cards?|zelle|recharge\s+(?:rs|inr)|"
            r"toll\s+(?:wallet|balance)|renew(?:ing)?\s+your\s+auto[- ]?protection|charged\s+[$£€₹]?\s?\d)\b"
        ),
        "Demands a small fee, parcel redelivery, unpaid toll, gift card, or urgent payment.",
    ),
    (
        "impersonation_cue",
        "Brand / Authority Impersonation Cue",
        16,
        re.compile(
            r"(?i)\b(police\s+dept|irs|hm\s+revenue|hmrc|social\s+security\s+admin|"
            r"fraud\s+(?:dept|team|desk)|security\s+alert|microsoft\s+support|geek\s+squad|norton\s+lifelock|"
            r"whatsapp\s+team|telegram\s+security|apple\s+id|paypal\s+security|amazon\s+(?:hr|delivery)|"
            r"usps|fedex|dhl\s+express|ups\b|royal\s+mail|evri|india\s+post|e[- ]?zpass|fastag|"
            r"hdfc\s+bank|icici|axis\s+bank|sbi\b|yono|chase|wells\s+fargo|bank\s+of\s+america|"
            r"verizon\s+security|t[- ]?mobile|ceo\b|hr\s+dept|hi\s+(?:mom|dad).*new\s+number|"
            r"dropped\s+my\s+phone|lost\s+my\s+wallet)\b"
        ),
        "References a trusted institution, carrier, bank, government body, or relative/executive persona.",
    ),
    (
        "callback_lure",
        "High-Risk Callback / External Contact",
        14,
        re.compile(
            r"(?i)\b(call\s+(?:immediately|now|officer|our\s+fraud\s+desk|to\s+avoid|to\s+cancel|dispute\s+now)|"
            r"message\s+whatsapp|contact\s+on\s+telegram|press\s+1\s+or\s+call|reply\s+stop\s+to\s+claim|"
            r"txt\s+\w+\s+to\s+\d{4,6}|text\s+\w+\s+to\s+\d{4,6})\b"
        ),
        "Directs the recipient to call an unverified number, WhatsApp, or premium shortcode.",
    ),
]

# Explicit protective phrases typically present in legitimate 2FA/OTP SMS
PROTECTIVE_OTP_RE = re.compile(
    r"(?i)\b(do\s+not\s+share|never\s+share|don't\s+share|do\s+not\s+disclose|"
    r"will\s+never\s+(?:call\s+or\s+text\s+)?ask\s+(?:you\s+)?for\s+(?:this|your)\s+(?:code|otp|pin)|"
    r"if\s+you\s+did\s+not\s+request\s+this,?\s*(?:you\s+can\s+)?safely\s+ignore|"
    r"no\s+action\s+needed\s+if\s+recognized)\b"
)


def _levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance (small domain labels only)."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _extract_registered_domain(host: str) -> Tuple[str, str, int]:
    """Return (registered_domain, tld, subdomain_depth) without external PSL calls."""
    host = host.lower().strip(".")
    parts = [p for p in host.split(".") if p]
    if len(parts) < 2:
        return host, "", 0
    # Handle common multi-part ccTLDs
    two_part_suffixes = {"co.uk", "gov.uk", "org.uk", "co.in", "gov.in", "ac.in", "com.au", "net.au"}
    last_two = ".".join(parts[-2:])
    if len(parts) >= 3 and last_two in two_part_suffixes:
        return ".".join(parts[-3:]), parts[-1], len(parts) - 3
    return last_two, parts[-1], len(parts) - 2


def _check_lookalike_domain(host: str, registered_domain: str) -> str | None:
    """Detect brand impersonation or typosquatting in a hostname."""
    sld = registered_domain.split(".")[0]
    for brand, official_domains in PROTECTED_BRANDS.items():
        # Skip official exact matches and official subdomains
        if any(registered_domain == off or host.endswith("." + off) for off in official_domains):
            continue
        # Brand keyword embedded in unrelated domain or subdomain (e.g., paypal-restore.click)
        if brand in host and registered_domain not in official_domains:
            return f"Brand '{brand}' appears in non-official domain '{registered_domain}'"
        # Close edit-distance typo on SLD (only for brands >= 5 chars to limit false positives)
        if len(brand) >= 5 and sld != brand:
            dist = _levenshtein_distance(sld, brand)
            if 1 <= dist <= 2:
                return f"Domain '{sld}' closely resembles protected brand '{brand}' (edit distance {dist})"
    return None


def analyze_urls_offline(raw_text: str, inspection_text: str | None = None) -> List[Dict[str, Any]]:
    """Extract and statically analyze URLs without ever fetching or resolving them."""
    settings = get_settings()
    allowlist = set(settings.allowlist_domains)
    blocklist = set(settings.blocklist_domains)

    # Search both lightly normalized text (handles hxxp/[.]) and unicode-cleaned text
    candidate_text = inspection_text if inspection_text is not None else normalize_for_inspection(raw_text)
    seen: Set[str] = set()
    findings: List[Dict[str, Any]] = []

    for match in URL_RE.finditer(candidate_text):
        raw_url = match.group(0).rstrip(".,;:!?\"')")
        if not raw_url:
            continue
        canonical_key = raw_url.lower()
        if canonical_key in seen:
            continue
        seen.add(canonical_key)

        has_scheme = bool(re.match(r"(?i)^https?://", raw_url))
        parse_target = raw_url if has_scheme else f"http://{raw_url}"
        parsed = urlparse(parse_target)
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
        path = parsed.path or ""

        if not host:
            continue

        flags: List[str] = []
        severity = 0
        registered_domain, tld, sub_depth = _extract_registered_domain(host)

        # Allowlist check
        is_allowlisted = registered_domain in allowlist or host in allowlist
        is_blocklisted = registered_domain in blocklist or host in blocklist

        if is_blocklisted:
            flags.append("Matches configured blocklist domain")
            severity += 65

        # Raw IP check
        is_ip = False
        try:
            ipaddress.ip_address(host)
            is_ip = True
            flags.append("Uses raw IP address instead of a domain name")
            severity += 50
        except ValueError:
            pass

        # Punycode / IDN homograph check
        if "xn--" in host:
            flags.append("Uses punycode (xn--) domain encoding (possible IDN homograph)")
            severity += 45

        # Non-standard port
        if port is not None and port not in (80, 443):
            flags.append(f"Uses non-standard port (:{port})")
            severity += 22

        # URL shortener
        if not is_ip and (host in URL_SHORTENERS or registered_domain in URL_SHORTENERS):
            flags.append("Uses URL shortener masking the final destination")
            severity += 30

        # Excessive subdomains
        if not is_ip and sub_depth >= 3:
            flags.append(f"Excessive subdomain depth ({sub_depth} levels)")
            severity += 20

        # High-risk TLD
        if not is_ip and not is_allowlisted and tld in HIGH_RISK_TLDS:
            flags.append(f"Uses high-risk/frequently abused TLD (.{tld})")
            severity += 24

        # Lookalike / brand impersonation
        if not is_ip and not is_allowlisted:
            lookalike = _check_lookalike_domain(host, registered_domain)
            if lookalike:
                flags.append(lookalike)
                severity += 45

        # Suspicious keywords in domain or path
        host_and_path = f"{host}{path}".lower()
        kw_hits = [kw for kw in PHISHING_DOMAIN_KEYWORDS if kw in host_and_path]
        if not is_allowlisted and kw_hits:
            sample_kws = ", ".join(kw_hits[:4])
            flags.append(f"Contains phishing-associated URL terms ({sample_kws})")
            severity += min(22, 8 + 4 * len(kw_hits))

        # Unencrypted HTTP with sensitive path keywords
        if has_scheme and parsed.scheme.lower() == "http" and kw_hits and not is_allowlisted:
            flags.append("Unencrypted HTTP link combined with sensitive action keywords")
            severity += 12

        # Defanged notation originally present in raw text
        if re.search(r"(?i)hxxps?://|\[\.\]|\(\.\)", raw_text):
            flags.append("Original message used defanged URL notation")
            severity += 10

        # Allowlisted domains stay low severity unless explicitly flagged with IP/punycode
        if is_allowlisted and not is_blocklisted and not is_ip and "xn--" not in host:
            severity = 0
            flags = ["Matches configured trusted allowlist domain"]

        severity = min(100, severity)
        risk_tag = "high" if severity >= 55 else ("medium" if severity >= 25 else "low")

        findings.append(
            {
                "url": raw_url,
                "domain": registered_domain if not is_ip else host,
                "host": host,
                "tld": tld if not is_ip else "IPv4",
                "port": port,
                "is_ip": is_ip,
                "is_shortener": (host in URL_SHORTENERS or registered_domain in URL_SHORTENERS),
                "is_punycode": "xn--" in host,
                "is_allowlisted": is_allowlisted,
                "is_blocklisted": is_blocklisted,
                "risk_tag": risk_tag,
                "severity_score": severity,
                "flags": flags,
            }
        )

    return findings


def extract_phone_indicators(raw_text: str) -> List[Dict[str, Any]]:
    """Extract phone numbers and shortcodes with lightweight offline risk annotations."""
    cleaned = strip_invisible_and_normalize_unicode(raw_text)
    seen: Set[str] = set()
    phones: List[Dict[str, Any]] = []

    for match in PHONE_RE.finditer(cleaned):
        raw_num = match.group(0).strip()
        digits = re.sub(r"\D", "", raw_num)
        # Skip plain 4-digit years or typical transaction OTP codes unless 5-digit shortcode
        if len(digits) < 5 or len(digits) > 15:
            continue
        if len(digits) == 5:
            # Check context to avoid mistaking a 5-digit OTP/ZIP code for a shortcode
            ctx_start = max(0, match.start() - 25)
            ctx = cleaned[ctx_start:match.start()].lower()
            if any(w in ctx for w in ("code", "otp", "pin", "zip", "order", "ticket", "ref", "#")):
                continue
        if len(digits) == 6:
            ctx_start = max(0, match.start() - 30)
            ctx = cleaned[ctx_start:match.start()].lower()
            if any(w in ctx for w in ("code", "otp", "pin", "passcode", "token", "rs", "inr", "$", "£", "€")):
                continue
        if digits in seen:
            continue
        seen.add(digits)

        notes: List[str] = []
        flag_level = "info"
        if re.match(r"^(?:0905|0906|0871|0870)", digits):
            notes.append("Premium-rate style prefix commonly seen in SMS scams")
            flag_level = "high"
        elif re.match(r"^(?:1800|1866|1888|0800)", digits):
            notes.append("Toll-free callback number (verify independently via official site)")
            flag_level = "medium"
        elif len(digits) == 5:
            notes.append("5-digit SMS shortcode")
            flag_level = "low"
        elif raw_num.startswith("+"):
            notes.append("International phone number")
            flag_level = "low"
        else:
            notes.append("Standard phone number reference")

        phones.append(
            {
                "number": raw_num,
                "digits_only": digits,
                "flag_level": flag_level,
                "notes": notes,
            }
        )
    return phones


def analyze_behavioral_indicators(raw_text: str, inspection_text: str | None = None) -> Dict[str, Any]:
    """Run deterministic linguistic & behavioral risk pattern checks."""
    text = inspection_text if inspection_text is not None else normalize_for_inspection(raw_text)
    indicators: List[Dict[str, Any]] = []
    suspicious_spans: List[Dict[str, Any]] = []
    total_points = 0
    seen_spans: Set[Tuple[str, str]] = set()

    for category, label, points, pattern, reason in BEHAVIORAL_RULES:
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        matched_phrases: List[str] = []
        for m in matches:
            phrase = m.group(0).strip()
            if phrase and phrase.lower() not in [p.lower() for p in matched_phrases]:
                matched_phrases.append(phrase)
                key = (category, phrase.lower())
                if key not in seen_spans:
                    seen_spans.add(key)
                    suspicious_spans.append(
                        {
                            "text": phrase,
                            "category": category,
                            "label": label,
                            "severity": "high" if points >= 28 else ("medium" if points >= 18 else "low"),
                        }
                    )
        total_points += points
        indicators.append(
            {
                "category": category,
                "label": label,
                "severity_points": points,
                "matches": matched_phrases[:5],
                "reason": reason,
            }
        )

    # Detect explicit benign 2FA warning phrase ("Do not share this code")
    protective_match = PROTECTIVE_OTP_RE.search(text)
    has_protective_warning = protective_match is not None

    # Check obfuscation cues on original raw text
    obfuscation_cues = detect_obfuscation_cues(raw_text)
    obfuscation_score = min(100, len(obfuscation_cues) * 35)
    if obfuscation_cues:
        indicators.append(
            {
                "category": "obfuscation",
                "label": "Filter-Evasion / Text Obfuscation",
                "severity_points": min(30, len(obfuscation_cues) * 15),
                "matches": obfuscation_cues,
                "reason": "Message uses visual or character tricks commonly employed to evade spam filters.",
            }
        )

    behavioral_score = min(100.0, float(total_points))
    return {
        "indicators": indicators,
        "suspicious_spans": suspicious_spans,
        "obfuscation_cues": obfuscation_cues,
        "obfuscation_score": float(obfuscation_score),
        "behavioral_score": behavioral_score,
        "has_protective_warning": has_protective_warning,
        "protective_phrase": protective_match.group(0) if protective_match else None,
    }


def classify_scam_category(
    is_flagged: bool,
    indicators: List[Dict[str, Any]],
    url_findings: List[Dict[str, Any]],
    raw_text: str,
) -> str | None:
    """Assign a human-readable scam category tag when a message is flagged."""
    if not is_flagged:
        return None
    cats = {ind["category"] for ind in indicators}
    lower = raw_text.lower()

    if "otp_harvesting" in cats or re.search(r"\b(otp|mfa|2fa|verification code|passcode|upi pin)\b", lower):
        if "otp_harvesting" in cats:
            return "OTP/MFA Harvesting"
    if re.search(r"\b(package|parcel|delivery|redelivery|usps|fedex|dhl|ups|evri|royal mail|customs|toll|ezpass|fastag|shipment)\b", lower):
        return "Smishing/Delivery"
    if "prize_refund_lure" in cats and re.search(r"\b(won|winner|lottery|prize|jackpot|gift card|airdrop|crypto|lucky draw|free iphone)\b", lower):
        return "Prize/Lottery"
    if re.search(r"\b(bank|hdfc|icici|sbi|yono|axis|chase|wellsfargo|wells fargo|paypal|bofa|kyc|pan|irs|hmrc|tax|wire|zelle|debit|credit card|electricity)\b", lower):
        return "Financial/Banking"
    if "impersonation_cue" in cats:
        return "Impersonation"
    if "credential_kyc" in cats or any(u["risk_tag"] in ("high", "medium") for u in url_findings):
        return "Smishing/Phishing"
    if "prize_refund_lure" in cats:
        return "Prize/Lottery"
    return "General Scam/Spam"


def compute_hybrid_risk_score(
    ml_probability: float,
    ml_threshold: float,
    url_findings: List[Dict[str, Any]],
    behavioral_result: Dict[str, Any],
    phone_indicators: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute transparent, deterministic hybrid risk score from ML + heuristic layers.

    Formula:
      ml_score        = clamp(ml_probability * 100, 0, 100)
      url_score       = max(url.severity_score) + 10 * (count_high_or_med - 1), capped at 100
      phone_bonus     = 22 if any high-risk prefix, 8 if callback lure + toll-free
      behavioral_raw  = behavioral_result["behavioral_score"] + phone_bonus (capped at 100)
      obfuscation     = behavioral_result["obfuscation_score"]

      If message contains explicit protective 2FA disclaimer ("do not share this code")
      AND has no risky URLs, no obfuscation, and no OTP-harvesting request:
          behavioral_score is dampened by 0.25x to avoid false positives on real 2FA codes.

      heuristic_score = min(100, 0.45 * url_score + 0.45 * behavioral_score + 0.10 * obfuscation)
      (Also floored at 0.85 * max(url_score, behavioral_score) when either exceeds 65 so
       a severe phishing URL isn't diluted by calm text.)

      final_score = 0.58 * ml_score + 0.42 * heuristic_score

    Explicit guardrails:
      - Single low-severity keyword guard: caps score at 48.0 when only 1 behavioral indicator
        fired, no URL risk exists, no obfuscation exists, and ml_probability < 0.35.
      - Severe offline threat floor: if a URL hits blocklist/raw-IP/punycode/lookalike AND
        behavioral_score >= 18, floor risk_score at 68.0 (High).
      - OTP harvesting floor: if explicit OTP harvesting request fired AND no protective
        warning, floor risk_score at 66.0 (High).
    """
    ml_score = max(0.0, min(100.0, ml_probability * 100.0))

    # URL score
    if url_findings:
        max_url = max(u["severity_score"] for u in url_findings)
        elevated_count = sum(1 for u in url_findings if u["severity_score"] >= 25)
        url_score = min(100.0, float(max_url + max(0, elevated_count - 1) * 10))
    else:
        url_score = 0.0

    # Phone risk contribution
    indicators = behavioral_result["indicators"]
    categories = {ind["category"] for ind in indicators}
    has_high_phone = any(p["flag_level"] == "high" for p in phone_indicators)
    has_toll_free = any(p["flag_level"] == "medium" for p in phone_indicators)
    phone_bonus = 22.0 if has_high_phone else (8.0 if (has_toll_free and "callback_lure" in categories) else 0.0)

    behavioral_score = min(100.0, behavioral_result["behavioral_score"] + phone_bonus)
    obfuscation_score = behavioral_result["obfuscation_score"]

    guardrails_applied: List[str] = []

    # Protective 2FA guard
    if (
        behavioral_result["has_protective_warning"]
        and url_score < 20
        and obfuscation_score == 0
        and "otp_harvesting" not in categories
        and not has_high_phone
    ):
        behavioral_score *= 0.25
        guardrails_applied.append(
            "Protective 2FA warning detected ('do not share') with no risky URLs; behavioral risk dampened."
        )

    heuristic_score = min(100.0, 0.45 * url_score + 0.45 * behavioral_score + 0.10 * obfuscation_score)
    max_single_heuristic = max(url_score, behavioral_score)
    if max_single_heuristic >= 65.0:
        heuristic_score = max(heuristic_score, 0.85 * max_single_heuristic)

    risk_score = 0.58 * ml_score + 0.42 * heuristic_score

    # Single-keyword guard
    if (
        len(indicators) == 1
        and url_score == 0
        and obfuscation_score == 0
        and ml_probability < 0.35
    ):
        if risk_score > 48.0:
            risk_score = 48.0
        guardrails_applied.append(
            "Single-keyword guardrail active: one heuristic keyword alone cannot trigger High risk."
        )

    # Severe offline threat floor (blocklist, raw IP, punycode, lookalike + social engineering)
    has_severe_url = any(
        u["is_blocklisted"] or u["is_ip"] or u["is_punycode"] or u["severity_score"] >= 45
        for u in url_findings
    )
    if has_severe_url and (behavioral_score >= 18.0 or obfuscation_score > 0):
        if risk_score < 68.0:
            risk_score = 68.0
            guardrails_applied.append(
                "Severe URL threat floor applied: high-risk link combined with social-engineering cues."
            )

    # Explicit OTP harvesting floor
    if "otp_harvesting" in categories and not behavioral_result["has_protective_warning"]:
        if risk_score < 66.0:
            risk_score = 66.0
            guardrails_applied.append(
                "OTP/MFA harvesting floor applied: message explicitly asks the recipient to disclose a security code."
            )

    # Also apply a mild ceiling for obviously clean messages with protective OTP phrasing
    if (
        behavioral_result["has_protective_warning"]
        and url_score == 0
        and obfuscation_score == 0
        and "otp_harvesting" not in categories
        and "credential_kyc" not in categories
        and "payment_parcel_demand" not in categories
        and ml_probability < 0.55
    ):
        if risk_score >= 35.0:
            risk_score = 24.0
            guardrails_applied.append(
                "Legitimate 2FA notice guardrail applied: standard security code reminder without phishing cues."
            )

    risk_score = round(max(0.0, min(100.0, risk_score)), 2)

    if risk_score >= 65.0:
        risk_level = "High"
    elif risk_score >= 35.0:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    # Determine final prediction label aligned with ML threshold + High heuristic risk
    ml_flagged = ml_probability >= ml_threshold
    is_scam = bool(risk_level == "High" or (ml_flagged and risk_level != "Low"))
    prediction = "Scam" if is_scam else "Legitimate"

    return {
        "prediction": prediction,
        "is_scam": is_scam,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "sub_scores": {
            "ml_score": round(ml_score, 2),
            "url_score": round(url_score, 2),
            "behavioral_score": round(behavioral_score, 2),
            "obfuscation_score": round(obfuscation_score, 2),
            "heuristic_score": round(heuristic_score, 2),
        },
        "weights": {
            "ml_weight": 0.58,
            "heuristic_weight": 0.42,
            "heuristic_breakdown": {"url": 0.45, "behavioral": 0.45, "obfuscation": 0.10},
        },
        "formula": "risk_score = 0.58 * ml_score + 0.42 * min(100, 0.45*url + 0.45*behavioral + 0.10*obfuscation) + guardrails",
        "guardrails_applied": guardrails_applied,
        "ml_flagged_at_threshold": ml_flagged,
        "ml_threshold": round(float(ml_threshold), 4),
    }


def build_safety_actions(risk_level: str, category: str | None, url_findings: List[Dict[str, Any]]) -> List[str]:
    """Return actionable, context-aware safety recommendations."""
    if risk_level == "Low":
        return [
            "No major scam signals detected, though always verify unexpected requests independently.",
            "Do not share one-time passcodes (OTPs) or passwords even if a message appears legitimate.",
            "If the message references an account change you did not make, check the official app directly.",
        ]

    actions: List[str] = [
        "Do NOT click any links or call phone numbers listed inside this message.",
        "Do NOT share OTPs, PINs, passwords, CVVs, or identity documents in reply.",
    ]
    if url_findings:
        actions.append("Navigate manually to the organization's official website or mobile app instead of using embedded URLs.")
    if category == "OTP/MFA Harvesting":
        actions.append("If you already shared a code, change your password immediately and revoke active sessions.")
    elif category == "Financial/Banking":
        actions.append("Contact your bank using the official phone number printed on the back of your card.")
    elif category == "Smishing/Delivery":
        actions.append("Check parcel status directly using your tracking number inside the carrier's official website/app.")
    elif category == "Prize/Lottery":
        actions.append("Be skeptical of upfront 'processing' or 'shipping' fees required to claim unexpected prizes.")
    else:
        actions.append("Verify the sender through a trusted channel before transferring money or personal data.")

    if risk_level == "High":
        actions.append("Report and block the sender (e.g., forward spam SMS to 7726 in the US/UK/Canada or your national cybercrime portal).")
    return actions
