"""Shared vocabulary, schema constants and text-normalization helpers.

See ``CONTRACT.md`` in the module root for the binding specification.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Sequence

LABELS: tuple[str, ...] = ("факт", "закон", "умение")
SCHEMA_VERSION: int = 1
DEFAULT_LEAF_CAP: int = 20
DEFAULT_MAX_DEPTH: int = 4
DEFAULT_BATCH_SIZE: int = 60
DEFAULT_UNIT_CHUNK: int = 25


@dataclass(frozen=True)
class Unit:
    """A window of records sharing the same ``(journal, doc, heading)`` run."""

    unit_id: str                 # "U000001"
    doc: str
    heading: str
    record_uids: tuple[str, ...]
    samples: tuple[str, ...]     # до 3 сводок для подсказки модели


# Anything that is not a letter/digit (including underscore) becomes a space.
_PUNCT_RE = re.compile(r"[_\W]+", re.UNICODE)
_WS_RE = re.compile(r"\s+", re.UNICODE)
_PREFIX_RE = re.compile(
    r"^\s*(?:§|глава|гл\.?|раздел|часть)\s*[0-9IVXLCDMivxlcdm]+\s*[.:)]?\s*",
    re.IGNORECASE,
)


def normalize_for_compare(text: str) -> str:
    """Normalize text for uid computation.

    Casefold, replace ``ё`` with ``е``, replace punctuation with spaces and
    collapse whitespace runs.
    """

    value = (text or "").casefold().replace("ё", "е")
    value = _PUNCT_RE.sub(" ", value)
    return " ".join(value.split())


def record_uid(text: str, label: str) -> str:
    """Return the journal-independent uid for ``(text, label)``.

    ``sha1(normalize_for_compare(text) + "\\x1f" + label)`` hex digest.
    Different labels always produce different uids.
    """

    payload = normalize_for_compare(text) + "\x1f" + label
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def normalize_title(title: str) -> str:
    """Normalize a node title for comparison and tokenization.

    Casefold, ``ё`` -> ``е``, strip numbering prefixes such as ``§ 3.`` or
    ``Глава 7:``, replace punctuation with spaces and collapse whitespace.
    """

    value = (title or "").casefold().replace("ё", "е").strip()
    while True:
        new_value = _PREFIX_RE.sub("", value, count=1)
        if new_value == value:
            break
        value = new_value
    value = _PUNCT_RE.sub(" ", value)
    return " ".join(value.split())


def title_tokens(text: str) -> set[str]:
    """Return words of length >= 3 from :func:`normalize_title`."""

    return {tok for tok in normalize_title(text).split() if len(tok) >= 3}


def title_similarity(
    a_title: str,
    a_keywords: Sequence[str],
    b_title: str,
    b_keywords: Sequence[str],
) -> float:
    """Jaccard similarity of title + keyword tokens, in ``[0, 1]``."""

    def _tokens(title: str, keywords: Sequence[str]) -> set[str]:
        tokens = title_tokens(title)
        for keyword in keywords or ():
            tokens |= title_tokens(str(keyword))
        return tokens

    a_tokens = _tokens(a_title, a_keywords)
    b_tokens = _tokens(b_title, b_keywords)
    union = a_tokens | b_tokens
    if not union:
        return 0.0
    return len(a_tokens & b_tokens) / len(union)
