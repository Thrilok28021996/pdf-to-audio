"""
TTS text normalization.

Converts numbers, abbreviations, and symbols into spoken form so the
TTS doesn't read "Mr." as "M-R" or "1990" as "one nine nine zero".

Falls back gracefully if num2words is not installed.
"""
import re
from typing import Optional

try:
    from num2words import num2words
    NUM2WORDS_AVAILABLE = True
except ImportError:
    NUM2WORDS_AVAILABLE = False
    num2words = None  # type: ignore


# Order matters: longer/more specific patterns first
ABBREVIATIONS = [
    # Brackets/parens — espeak treats these as word separators causing count mismatch
    (re.compile(r"\(([^)]*)\)"), r"\1"),     # (text) → text
    (re.compile(r"\[([^\]]*)\]"), r"\1"),    # [text] → text
    (re.compile(r"\{([^}]*)\}"), r"\1"),     # {text} → text

    # Punctuation that TTS can't speak — convert to natural pauses/words
    (re.compile(r"\.{2,}|…"), ", "),         # ellipsis → brief pause
    (re.compile(r"\s*—\s*"), ", "),           # em dash → brief pause
    (re.compile(r"\s*–\s*"), " to "),         # en dash (ranges) → "to"
    (re.compile(r"\s*/\s*"), " or "),         # slash → "or"
    (re.compile(r"[*#@^~`|\\]"), " "),        # misc symbols → space

    (re.compile(r"\bMr\."), "Mister"),
    (re.compile(r"\bMrs\."), "Missus"),
    (re.compile(r"\bMs\."), "Miss"),
    (re.compile(r"\bDr\."), "Doctor"),
    (re.compile(r"\bProf\."), "Professor"),
    (re.compile(r"\bSt\."), "Saint"),
    (re.compile(r"\bJr\."), "Junior"),
    (re.compile(r"\bSr\."), "Senior"),
    (re.compile(r"\bvs\."), "versus"),
    (re.compile(r"\betc\."), "et cetera"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bA\.M\.", re.IGNORECASE), "A M"),
    (re.compile(r"\bP\.M\.", re.IGNORECASE), "P M"),
    (re.compile(r"\bU\.S\.A?\.", re.IGNORECASE), "United States"),
    (re.compile(r"&"), " and "),
]

# Numbers
DOLLAR_RE = re.compile(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)")
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
DECADE_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})s\b")
ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def _safe_num2words(value, **kwargs) -> Optional[str]:
    if not NUM2WORDS_AVAILABLE:
        return None
    try:
        return num2words(value, **kwargs)
    except Exception:
        return None


def _dollar_sub(match: re.Match) -> str:
    raw = match.group(1).replace(",", "")
    try:
        amount = float(raw) if "." in raw else int(raw)
    except ValueError:
        return match.group(0)
    words = _safe_num2words(amount)
    if words is None:
        return match.group(0)
    unit = "dollar" if amount == 1 else "dollars"
    return f"{words} {unit}"


def _percent_sub(match: re.Match) -> str:
    raw = match.group(1)
    try:
        value = float(raw) if "." in raw else int(raw)
    except ValueError:
        return match.group(0)
    words = _safe_num2words(value)
    if words is None:
        return match.group(0)
    return f"{words} percent"


def _year_sub(match: re.Match) -> str:
    year = int(match.group(1))
    words = _safe_num2words(year, to="year")
    return words if words else match.group(0)


def _decade_sub(match: re.Match) -> str:
    year = int(match.group(1))
    words = _safe_num2words(year, to="year")
    if words is None:
        return match.group(0)
    return f"{words}s"


def _ordinal_sub(match: re.Match) -> str:
    n = int(match.group(1))
    words = _safe_num2words(n, to="ordinal")
    return words if words else match.group(0)


def _number_sub(match: re.Match) -> str:
    raw = match.group(0)
    try:
        value = float(raw) if "." in raw else int(raw)
    except ValueError:
        return raw
    words = _safe_num2words(value)
    return words if words else raw


def normalize_text(text: str) -> str:
    """Apply all TTS-friendly substitutions."""
    if not text:
        return text

    for pattern, replacement in ABBREVIATIONS:
        text = pattern.sub(replacement, text)

    if NUM2WORDS_AVAILABLE:
        text = DOLLAR_RE.sub(_dollar_sub, text)
        text = PERCENT_RE.sub(_percent_sub, text)
        text = DECADE_RE.sub(_decade_sub, text)
        text = YEAR_RE.sub(_year_sub, text)
        text = ORDINAL_RE.sub(_ordinal_sub, text)
        text = NUMBER_RE.sub(_number_sub, text)

    # Collapse runs of spaces/tabs — but never touch newlines. Flattening "\n\n"
    # to a space is what silently killed paragraph detection (and therefore every
    # paragraph/scene pause) before chunking.
    text = MULTI_SPACE_RE.sub(" ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text
