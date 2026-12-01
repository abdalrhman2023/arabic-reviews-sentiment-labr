"""Arabic light text normalization and dynamic rating-to-label mapping."""

import html
import re
from typing import Iterable, Tuple

import pandas as pd

# Regex patterns compiled once for reuse across EDA, training, evaluation, and inference.
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
# Arabic diacritics / tashkeel and Quranic annotation marks (never removes letters).
_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670]")
_TATWEEL_RE = re.compile(r"\u0640")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
_ALEF_RE = re.compile(r"[إأآا]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_arabic_text(text: object) -> str:
    """Apply light Arabic normalization without stopword removal or stemming.

    Steps:
    1. Handle null/non-string values safely and unescape HTML entities.
    2. Remove HTML tags and URLs.
    3. Remove Arabic diacritics (tashkeel) and tatweel (kashida).
    4. Collapse character repetitions (>2 -> 2).
    5. Normalize Alef variants (إأآا -> ا).
    6. Normalize whitespace.

    Negation words (e.g., مش، لا، لم، لن، ليس، غير) are explicitly preserved.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    cleaned = html.unescape(str(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    cleaned = _TATWEEL_RE.sub("", cleaned)
    cleaned = _REPEATED_CHAR_RE.sub(r"\1\1", cleaned)
    cleaned = _ALEF_RE.sub("ا", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def infer_star_offset(raw_ratings: Iterable[int]) -> Tuple[int, str]:
    """Dynamically determine whether raw ratings are 0..4 or 1..5."""
    unique_vals = sorted({int(v) for v in raw_ratings})
    if not unique_vals:
        raise ValueError("Cannot infer rating scale from empty ratings.")

    min_val, max_val = unique_vals[0], unique_vals[-1]
    if min_val == 0 and max_val == 4 and set(unique_vals).issubset({0, 1, 2, 3, 4}):
        return 1, "0..4 (0-indexed; +1 offset applied to obtain 1..5 stars)"
    if min_val == 1 and max_val == 5 and set(unique_vals).issubset({1, 2, 3, 4, 5}):
        return 0, "1..5 (1-indexed stars)"

    raise ValueError(
        f"Unexpected raw rating values: {unique_vals}. Expected 0..4 or 1..5."
    )


def map_star_to_label(star_rating: int, num_classes: int = 3) -> int:
    """Map a 1..5 star rating to a 3-class or 5-class integer label."""
    if star_rating not in {1, 2, 3, 4, 5}:
        raise ValueError(f"Expected star rating in 1..5, got {star_rating}.")

    if num_classes == 3:
        if star_rating in (1, 2):
            return 0  # Negative
        if star_rating == 3:
            return 1  # Neutral
        return 2  # Positive (4-5 stars)

    if num_classes == 5:
        return star_rating - 1

    raise ValueError(f"Unsupported num_classes={num_classes}. Expected 3 or 5.")


def map_ratings_series(
    raw_ratings: pd.Series, num_classes: int = 3
) -> Tuple[pd.Series, pd.Series, str]:
    """Convert a raw rating Series to (stars_1_to_5, target_labels, scale_description)."""
    numeric = pd.to_numeric(raw_ratings, errors="raise").astype(int)
    offset, scale_desc = infer_star_offset(numeric.unique())
    stars = numeric + offset
    labels = stars.apply(lambda s: map_star_to_label(int(s), num_classes=num_classes))
    return stars, labels, scale_desc
