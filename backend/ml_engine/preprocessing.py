"""Adversarial text normalization and preprocessing for ScamShield.

All functions in this module are stateless and module-level so scikit-learn
pipelines referencing them serialize cleanly with Joblib across environments.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Pattern

try:
    from unidecode import unidecode as _unidecode
except ImportError:  # pragma: no cover - unidecode is in requirements.txt
    _unidecode = None

# Zero-width, bidi override, soft hyphen, and invisible formatting characters
INVISIBLE_CHARS_RE: Pattern[str] = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u3164\uffa0]"
)

# High-confidence Cyrillic/Greek/Symbol homoglyphs mapped to ASCII equivalents
HOMOGLYPH_MAP: Dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u0455": "s", "\u0501": "d", "\u051b": "q", "\u051d": "w", "\u04cf": "l",
    # Cyrillic uppercase
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
    "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
    "\u0425": "X", "\u0406": "I", "\u0405": "S", "\u0408": "J",
    # Greek lookalikes
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03bf": "o", "\u03c1": "p",
    "\u03c5": "u", "\u03bd": "v", "\u03c7": "x", "\u0391": "A", "\u0392": "B",
    "\u0395": "E", "\u0396": "Z", "\u0397": "H", "\u0399": "I", "\u039a": "K",
    "\u039c": "M", "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a5": "Y", "\u03a7": "X",
    # Punctuation / dashes
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2212": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2024": ".", "\u3002": ".", "\uff0e": ".", "\u2044": "/", "\uff0f": "/",
}
HOMOGLYPH_TABLE = str.maketrans(HOMOGLYPH_MAP)

# URLs (http/https, www., bare IPv4 URLs, and common domain/path shapes)
# Strictly non-executing regex matching only.
URL_RE: Pattern[str] = re.compile(
    r"""(?xi)
    \b(?:
        (?:https?://|hxxps?://)[^\s<>"'\)\]]+
        | www\.[a-z0-9-]+(?:\.[a-z0-9-]+)+(?::\d{1,5})?(?:/[^\s<>"'\)\]]*)?
        | (?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?:/[^\s<>"'\)\]]*)?
        | [a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\.(?:
            com|net|org|info|biz|co|io|me|ly|gl|gd|cc|to|tv|us|uk|in|ca|au|de|fr|ru|cn|
            xyz|top|vip|club|shop|store|online|site|website|live|link|click|buzz|work|
            support|security|verify|update|account|bank|pay|app|zip|mov|icu|cyou|tk|ml|ga|cf|gq|sbs|cfd|lat|rest
        )(?::\d{1,5})?(?:/[^\s<>"'\)\]]*)?
    )
    """
)

EMAIL_RE: Pattern[str] = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")

# Phone numbers (international, US/UK/IN mobile formats, shortcodes like 87121 or 56767)
PHONE_RE: Pattern[str] = re.compile(
    r"""(?x)
    (?<!\w)
    (?:
        \+?\d{1,3}[\s.\-()]?\(?\d{2,5}\)?[\s.\-()]?\d{3,5}[\s.\-()]?\d{3,5}
        | \b\d{5}\b
        | \b(?:0800|0870|0871|0905|0906|1800|1866|1888)[\s\-]?\d{3}[\s\-]?\d{3,4}\b
    )
    (?!\w)
    """
)

# Currency amounts (e.g., $500, £1000, €250, ₹5000, Rs. 500, USD 1,200)
MONEY_RE: Pattern[str] = re.compile(
    r"""(?xi)
    (?:[$£€₹¥]\s?\d[\d,]*(?:\.\d{1,2})?)
    | (?:\b(?:rs\.?|inr|usd|gbp|eur|aud|cad)\s?\d[\d,]*(?:\.\d{1,2})?\b)
    | (?:\b\d[\d,]*(?:\.\d{1,2})?\s?(?:dollars?|pounds?|euros?|rupees?|usd|gbp|inr|eur)\b)
    """
)

# Explicit OTP / verification code mentions followed by 4-8 digits
OTP_CODE_RE: Pattern[str] = re.compile(
    r"(?i)\b(otp|code|pin|passcode|token|cvv|verification(?:\s+code)?)\b([^0-9\n]{0,18})\b(\d{4,8})\b"
)

# Spaced/punctuated single-character obfuscation (e.g., "B @ n k", "v-e-r-i-f-y", "a.c.c.o.u.n.t")
SPACED_OBFUSCATED_RE: Pattern[str] = re.compile(
    r"\b(?:[a-zA-Z0-9@$!][.\-_*+\s]){2,}[a-zA-Z0-9@$!]\b"
)

# Defanged dot/scheme patterns inside suspicious SMS (e.g., hxxp://, example[.]com)
DEFANG_DOT_RE: Pattern[str] = re.compile(r"\[\.\]|\(\.\)")
DEFANG_SCHEME_RE: Pattern[str] = re.compile(r"(?i)\bhxxp(s?)://")

# Inline leetspeak replacements inside alphabetic-heavy tokens
LEET_MAP = str.maketrans({
    "@": "a",
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "$": "s",
    "!": "i",
})

# Common short English words that shouldn't be accidentally glued by spaced-char regex
VALID_SHORT_WORDS = {
    "a", "i", "is", "it", "in", "to", "of", "on", "at", "by", "or", "as", "an",
    "be", "do", "go", "he", "me", "my", "no", "so", "up", "us", "we", "ok", "hi",
}


def strip_invisible_and_normalize_unicode(text: str) -> str:
    """Apply NFKC normalization, remove zero-width/bidi chars, and map homoglyphs."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = INVISIBLE_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.translate(HOMOGLYPH_TABLE)
    if _unidecode is not None:
        # Preserve basic ASCII currency symbols before unidecode strips/rewrites them
        cleaned = (
            cleaned.replace("£", " GBP ")
            .replace("€", " EUR ")
            .replace("₹", " INR ")
        )
        cleaned = _unidecode(cleaned)
    return cleaned


def defang_text(text: str) -> str:
    """Normalize common defanging tricks like hxxp:// and example[.]com."""
    text = DEFANG_SCHEME_RE.sub(r"http\1://", text)
    text = DEFANG_DOT_RE.sub(".", text)
    return text


def _collapse_obfuscated_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    parts = re.split(r"[.\-_*+\s]+", raw.strip())
    if len(parts) < 3:
        return raw
    # Do not collapse ordinary short-word sequences like "i am ok" or "to go in"
    if all(part.isalpha() and len(part) == 1 for part in parts):
        joined = "".join(parts)
        # Only collapse sequences of 3+ single characters when separated by
        # punctuation or whitespace (e.g., "b a n k", "v-e-r-i-f-y", "o.t.p")
        if re.search(r"[.\-_*+]", raw) or len(parts) >= 3:
            # Skip common acronyms/initials pattern if it contains digits? keep it.
            return joined
    if re.search(r"[.\-_*+@$!]", raw) and all(len(part) <= 2 for part in parts):
        candidate = "".join(parts).translate(LEET_MAP)
        return candidate
    return raw


def deobfuscate_tokens(text: str) -> str:
    """Collapse spaced/punctuated obfuscations and inline leetspeak inside words."""
    # First handle spaced/punctuated words like "B @ n k", "v-e-r-i-f-y", "O.T.P"
    # Use word-level replacement carefully so sentences aren't mangled.
    result_parts: List[str] = []
    idx = 0
    for match in SPACED_OBFUSCATED_RE.finditer(text):
        result_parts.append(text[idx:match.start()])
        span = match.group(0)
        collapsed = _collapse_obfuscated_match(match)
        # Extra guard: if it's purely space-separated single chars like "i s a"
        # wait, "u r a" happens in casual SMS; skip if contains mostly vowels/common words
        if " " in span and not re.search(r"[.\-_*+@$!]", span):
            tokens = span.split()
            if len(tokens) == 3 and all(t.lower() in {"i", "a", "u", "r", "k", "c", "y", "n", "m", "d", "b"} for t in tokens):
                collapsed = span
        result_parts.append(collapsed)
        idx = match.end()
    result_parts.append(text[idx:])
    text = "".join(result_parts)

    # Collapse punctuation inserted inside single words: e.g., v*e*r*i*f*y or b@nk
    def _normalize_mixed_word(word: str) -> str:
        if word.startswith("TOK") or word.startswith("http") or "/" in word or "." in word:
            return word
        # Only rewrite mixed alpha+symbol/digit leet tokens like p@ssw0rd, b@nk, 0tp, v3rify, fr33
        if re.search(r"[a-zA-Z]", word) and re.search(r"[@$!013457]", word):
            # Avoid corrupting legitimate alphanumeric words like "2nd", "3pm", "100k", "covid19", "mp3"
            if re.fullmatch(r"\d+(?:st|nd|rd|th|am|pm|k|m|gb|mb|kb|hr|hrs|min|mins|sec|x|p)", word, re.IGNORECASE):
                return word
            if re.fullmatch(r"[a-zA-Z]+\d{1,2}", word):
                return word
            return word.translate(LEET_MAP)
        return word

    words = text.split()
    normalized_words = []
    for w in words:
        # Handle "B@nk" or "B @ n k" remaining single-word obfuscation
        if re.fullmatch(r"[a-zA-Z@$!013457]{2,20}", w):
            normalized_words.append(_normalize_mixed_word(w))
        else:
            normalized_words.append(w)
    return " ".join(normalized_words)


def _deobfuscate_non_entity_segments(text: str) -> str:
    """Apply spaced-word collapse and inline leet normalization while leaving
    placeholder tokens like __URL__ untouched."""
    # Handle "B @ n k" explicitly where '@' is surrounded by spaces
    text = re.sub(
        r"(?i)\b([a-z0-9])\s+([@$!])\s+([a-z0-9])(?:\s+([a-z0-9]))?(?:\s+([a-z0-9]))?(?:\s+([a-z0-9]))?\b",
        lambda m: "".join(g for g in m.groups() if g).translate(LEET_MAP),
        text,
    )
    # Collapse repeated punctuation inside single words like "v-e-r-i-f-y" or "a.c.c.o.u.n.t"
    text = re.sub(
        r"\b(?:[a-zA-Z0-9@$!][\-_*+]){2,}[a-zA-Z0-9@$!]\b",
        lambda m: re.sub(r"[\-_*+]", "", m.group(0)).translate(LEET_MAP),
        text,
    )
    # Collapse spaced single letters of length >= 4 (e.g. "b a n k", "v e r i f y")
    text = re.sub(
        r"\b(?:[a-zA-Z]\s){3,}[a-zA-Z]\b",
        lambda m: m.group(0).replace(" ", ""),
        text,
    )
    # Handle 3-letter spaced high-signal terms like "o t p", "k y c", "p i n", "c v v"
    text = re.sub(
        r"(?i)\b(o\s+t\s+p|k\s+y\s+c|p\s+i\s+n|c\s+v\s+v|u\s+p\s+i|s\s+m\s+s|u\s+r\s+l)\b",
        lambda m: m.group(1).replace(" ", ""),
        text,
    )
    return deobfuscate_tokens(text)


def preprocess_text(text: str) -> str:
    """Full adversarial normalization pipeline for ML vectorization.

    Steps:
    1. Unicode NFKC normalization, invisible char stripping, homoglyph mapping.
    2. Defanging normalization (`hxxp://`, `[.]`).
    3. Replace structured entities (URLs, emails, OTP codes, money, phones)
       with canonical marker tokens so TF-IDF generalizes across unseen values.
    4. De-obfuscate spaced/punctuated/leetspeak words (`B @ n k` -> `bank`,
       `v-e-r-i-f-y` -> `verify`, `0TP` -> `otp`).
    5. Lowercase, normalize punctuation/whitespace while preserving markers and `!`, `?`.
    """
    if not isinstance(text, str):
        return ""

    # Step 1 & 2
    s = strip_invisible_and_normalize_unicode(text)
    s = defang_text(s)

    # Preserve emphasis signals before stripping punctuation
    has_exclaim = "!" in s
    has_urgent_caps = bool(re.search(r"\b[A-Z]{4,}\b", s))

    # Step 3: Extract & mark structured entities before de-obfuscation destroys dots/digits
    s = EMAIL_RE.sub(" tokemail ", s)
    s = URL_RE.sub(" tokurl ", s)
    s = OTP_CODE_RE.sub(lambda m: f" {m.group(1)} tokotpcode ", s)
    s = MONEY_RE.sub(" tokmoney ", s)
    s = PHONE_RE.sub(" tokphone ", s)

    # Step 4: De-obfuscate adversarial spacing / punctuation / leet
    s = _deobfuscate_non_entity_segments(s)

    # Step 5: Lowercase and standardize characters
    s = s.lower()
    # Replace remaining numbers with a generic marker so unseen IDs don't bloat vocabulary
    s = re.sub(r"\b\d+\b", " toknum ", s)
    # Remove punctuation except apostrophes and spaces
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    # Collapse repeated characters like "freeeeee" -> "free", "urrrgent" -> "urrgent"
    s = re.sub(r"([a-z])\1{2,}", r"\1\1", s)
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()

    # Append subtle stylistic cue tokens if present
    extras: List[str] = []
    if has_exclaim:
        extras.append("tokexclaim")
    if has_urgent_caps:
        extras.append("tokcaps")
    if extras:
        s = f"{s} {' '.join(extras)}".strip()

    return s


def preprocess_corpus(texts: List[str]) -> List[str]:
    """Batch-apply preprocess_text to an iterable/sequence of SMS strings."""
    return [preprocess_text(t) for t in texts]


def normalize_for_inspection(text: str) -> str:
    """Lighter normalization for rule/heuristic matching and UI display analysis.

    Removes invisible characters, maps homoglyphs, defangs URLs, and collapses
    spaced/punctuated obfuscations while keeping original URLs/phones/numbers readable.
    """
    if not isinstance(text, str):
        return ""
    s = strip_invisible_and_normalize_unicode(text)
    s = defang_text(s)
    # Protect URLs and emails from spaced/leet rewrites
    placeholders: Dict[str, str] = {}

    def _stash(match: re.Match[str]) -> str:
        key = f"__PH_{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key

    s = URL_RE.sub(_stash, s)
    s = EMAIL_RE.sub(_stash, s)
    s = _deobfuscate_non_entity_segments(s)
    for key, original in placeholders.items():
        s = s.replace(key, original)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def detect_obfuscation_cues(raw_text: str) -> List[str]:
    """Return human-readable obfuscation techniques detected in the raw message."""
    cues: List[str] = []
    if not raw_text:
        return cues
    if INVISIBLE_CHARS_RE.search(raw_text):
        cues.append("Contains invisible/zero-width Unicode characters")
    if any(ch in HOMOGLYPH_MAP for ch in raw_text):
        cues.append("Contains Unicode homoglyph/confusable characters")
    if DEFANG_SCHEME_RE.search(raw_text) or DEFANG_DOT_RE.search(raw_text):
        cues.append("Contains defanged URL notation (e.g., hxxp or [.])")
    if re.search(r"(?i)\b[a-z0-9]\s+[@$!]\s+[a-z0-9]", raw_text) or re.search(
        r"\b(?:[a-zA-Z0-9@$!][\-_*+]){2,}[a-zA-Z0-9@$!]\b", raw_text
    ):
        cues.append("Uses spaced or punctuated character obfuscation")
    if re.search(r"\b(?:[a-zA-Z]\s){3,}[a-zA-Z]\b", raw_text):
        cues.append("Uses spaced-out lettering to evade keyword filters")
    if re.search(r"(?i)\b[a-z]*[@$!][a-z]+\b|\b[a-z]+[013457][a-z]+\b", raw_text):
        # Ignore common legitimate symbols like email/URLs by stripping them first
        stripped = URL_RE.sub("", EMAIL_RE.sub("", raw_text))
        if re.search(r"(?i)\b[a-z]*[@$!][a-z]+\b|\b[a-z]+[013457][a-z]+\b", stripped):
            cues.append("Uses leetspeak symbol/digit substitutions inside words")
    return cues
