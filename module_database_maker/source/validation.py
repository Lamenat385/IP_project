"""Validation of one model record against the contract rules (CONTRACT 6.7).

Every ``E_*`` code from the table is implemented here.  Validation never
raises: a broken record, a broken journal or an unexpected error turns into a
failed ``ValidationResult`` so one bad record cannot stop a run.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .schema import (
    LABELS,
    Block,
    ModelRecord,
    normalize_for_compare,
    normalize_label,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle
    from .config import Config
    from .journal import Journal

#: Fallbacks used when a Config-like object does not expose the field.
_DEFAULT_MAX_SUMMARY_CHARS = 200
_DEFAULT_MIN_TEXT_CHARS = 20
_DEFAULT_GROUNDING_MIN = 0.30

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*", re.UNICODE)

#: "See above / same place" style references in a summary (TASK 31).
#: ``(?<!\d\s)`` keeps the unit "см." ("5 см.") from matching as "см.".
_SUMMARY_REFERENCE_RE = re.compile(
    r"(?<!\d\s)\bсм\."
    r"|\bсмотри\b"
    r"|\bтам\s+же\b"
    r"|\bпредыдущ\w*"
    r"|\b(?:вышесказанн|вышеуказанн|вышеизложенн|вышеназванн)\w*"
    r"|\bвыше\s+(?:сказанн|указанн|изложенн|приведенн|описанн)\w*"
    r"|\bвыше\b(?!\s*(?:\d|нул|норм|средн|порог|уровн|температур|единиц))"
    r"|\bранее\b",
    re.IGNORECASE | re.UNICODE,
)

#: References inside the record text (TASK 31).  A bare "выше" is not enough:
#: it may be a legitimate comparison ("температура выше 100 °C").
_TEXT_REFERENCE_RE = re.compile(
    r"(?<!\d\s)\bсм\."
    r"|\bсмотри\b"
    r"|\bтам\s+же\b"
    r"|\b(?:вышесказанн|вышеуказанн|вышеизложенн|вышеназванн)\w*"
    r"|\bвыше\s+(?:сказанн|указанн|изложенн|приведенн|описанн)\w*"
    r"|\bпредыдущ\w*\s+"
    r"(?:пункт|правил|раздел|запис|абзац|глав|параграф|теорет|пример|формул)"
    r"|\bв\s+(?:предыдущем|прошлом)\s+(?:пункте|разделе|параграфе|абзаце)"
    r"|как\s+(?:\w+\s+){0,2}"
    r"(?:сказано|указано|отмечено|описано|показано|говорилось)\s+"
    r"(?:выше|ранее|ниже|прежде)",
    re.IGNORECASE | re.UNICODE,
)


#: Validation codes from CONTRACT 6.7 (TASK items 21, 31, 32, 36-42).
E_LABEL = "E_LABEL"
E_SUMMARY_EMPTY = "E_SUMMARY_EMPTY"
E_SUMMARY_TOO_LONG = "E_SUMMARY_TOO_LONG"
E_SUMMARY_REFERENCE = "E_SUMMARY_REFERENCE"
E_TEXT_EMPTY = "E_TEXT_EMPTY"
E_TEXT_SHORT = "E_TEXT_SHORT"
E_TEXT_REFERENCE = "E_TEXT_REFERENCE"
E_BLOCK_UNKNOWN = "E_BLOCK_UNKNOWN"
E_BLOCK_NOT_CENTRAL = "E_BLOCK_NOT_CENTRAL"
E_DUPLICATE = "E_DUPLICATE"
E_NUMERIC_NO_VALUE = "E_NUMERIC_NO_VALUE"
E_NOT_GROUNDED = "E_NOT_GROUNDED"
#: Safety net only: validation itself must never raise.
E_INTERNAL = "E_INTERNAL"


@dataclass(frozen=True)
class Issue:
    """One validation problem."""

    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass
class ValidationResult:
    """Aggregated validation outcome for one record."""

    ok: bool
    issues: list[Issue] = field(default_factory=list)

    def error_text(self) -> str:
        """One line per issue, suitable for a repair prompt."""

        return "\n".join(str(issue) for issue in self.issues)

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]


def _as_text(record: Any, name: str) -> str:
    """Best-effort string field access that never raises."""

    value = getattr(record, name, "") if record is not None else ""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return str(value)
    except Exception:  # noqa: BLE001
        return ""


def _trigram_counts(text: str) -> Counter[str]:
    """Character-trigram counts over normalized text."""

    normalized = normalize_for_compare(text)
    if not normalized:
        return Counter()
    if len(normalized) < 3:
        return Counter({normalized: 1})
    return Counter(normalized[i:i + 3] for i in range(len(normalized) - 2))


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    shared = sum(count * right.get(gram, 0) for gram, count in left.items())
    if shared <= 0:
        return 0.0
    norm_left = math.sqrt(sum(count * count for count in left.values()))
    norm_right = math.sqrt(sum(count * count for count in right.values()))
    if norm_left <= 0 or norm_right <= 0:
        return 0.0
    return shared / (norm_left * norm_right)


def _canonical_number(raw: str) -> str:
    """Normalize ``1,50`` / ``1.5`` / ``007`` to one comparable string."""

    cleaned = raw.replace(",", ".").rstrip(".")
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    if value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return repr(value)


def _number_values(text: str) -> set[str]:
    values: set[str] = set()
    for match in _NUMBER_RE.finditer(text or ""):
        raw = match.group(0)
        values.add(raw)
        values.add(_canonical_number(raw))
    return values


def _missing_numbers(text: str, window_text: str) -> list[str]:
    available = _number_values(window_text)
    missing: set[str] = set()
    for match in _NUMBER_RE.finditer(text or ""):
        raw = match.group(0)
        if raw not in available and _canonical_number(raw) not in available:
            missing.add(raw)
    return sorted(missing)


class Validator:
    """Checks one ``ModelRecord`` against the contract rules."""

    def __init__(self, cfg: Config, journal: Journal | None = None) -> None:
        self.cfg = cfg
        self.journal = journal
        self.logger = logging.getLogger("dbmaker")

    # -- config accessors -------------------------------------------------

    def _cfg_int(self, name: str, default: int) -> int:
        try:
            value = getattr(self.cfg, name, default)
            return int(value)
        except (TypeError, ValueError):
            return default

    def _cfg_float(self, name: str, default: float) -> float:
        try:
            value = getattr(self.cfg, name, default)
            return float(value)
        except (TypeError, ValueError):
            return default

    def _cfg_bool(self, name: str, default: bool) -> bool:
        value = getattr(self.cfg, name, default)
        return bool(default if value is None else value)

    # -- public API -------------------------------------------------------

    def validate(
        self,
        record: ModelRecord,
        window: Sequence[Block],
        central_id: str,
    ) -> ValidationResult:
        """Return all issues found in ``record``; never raises."""

        issues: list[Issue] = []
        try:
            self._collect(record, window, central_id, issues)
        except Exception as exc:  # noqa: BLE001 - one record must not stop a run
            self.logger.warning("validation failed unexpectedly: %r", exc, exc_info=True)
            issues.append(
                Issue(E_INTERNAL, f"validation failed unexpectedly: {exc!r}")
            )
        return ValidationResult(ok=not issues, issues=issues)

    def _collect(
        self,
        record: ModelRecord,
        window: Sequence[Block],
        central_id: str,
        issues: list[Issue],
    ) -> None:
        label = _as_text(record, "label")
        summary = _as_text(record, "summary")
        text = _as_text(record, "text")
        block_id = _as_text(record, "block_id")

        canonical = normalize_label(label)
        if canonical is None:
            issues.append(
                Issue(
                    E_LABEL,
                    f"метка {label!r} недопустима; нужна одна из {list(LABELS)}",
                )
            )

        max_summary = self._cfg_int("max_summary_chars", _DEFAULT_MAX_SUMMARY_CHARS)
        min_text = self._cfg_int("min_text_chars", _DEFAULT_MIN_TEXT_CHARS)

        if not summary.strip():
            issues.append(Issue(E_SUMMARY_EMPTY, "описание записи пустое"))
        else:
            if len(summary) > max_summary:
                issues.append(
                    Issue(
                        E_SUMMARY_TOO_LONG,
                        f"описание длиной {len(summary)} символов "
                        f"превышает {max_summary}",
                    )
                )
            if _SUMMARY_REFERENCE_RE.search(summary):
                issues.append(
                    Issue(
                        E_SUMMARY_REFERENCE,
                        f"описание является отсылкой: {summary.strip()[:80]!r}",
                    )
                )

        if not text.strip():
            issues.append(Issue(E_TEXT_EMPTY, "текст записи пуст"))
        else:
            if len(text) < min_text:
                issues.append(
                    Issue(
                        E_TEXT_SHORT,
                        f"текст короче {min_text} символов (сейчас {len(text)})",
                    )
                )
            if _TEXT_REFERENCE_RE.search(text):
                issues.append(
                    Issue(
                        E_TEXT_REFERENCE,
                        "текст ссылается на другие места учебника "
                        "и не является самостоятельным",
                    )
                )

        window_ids: list[str] = []
        for block in window or ():
            block_ident = getattr(block, "id", None)
            if block_ident is not None:
                window_ids.append(str(block_ident))

        if block_id not in window_ids:
            issues.append(
                Issue(
                    E_BLOCK_UNKNOWN,
                    f"block_id {block_id!r} отсутствует в окне (есть: {window_ids})",
                )
            )
        elif central_id and block_id != central_id:
            issues.append(
                Issue(
                    E_BLOCK_NOT_CENTRAL,
                    f"block_id {block_id!r} не является центральным "
                    f"({central_id!r})",
                )
            )

        if summary.strip() and text.strip() and self.journal is not None:
            has_duplicate = getattr(self.journal, "has_duplicate", None)
            if callable(has_duplicate):
                try:
                    duplicate = bool(has_duplicate(summary, text))
                except Exception as exc:  # noqa: BLE001
                    self.logger.warning(
                        "duplicate check failed: %r", exc, exc_info=True
                    )
                    duplicate = False
                if duplicate:
                    issues.append(
                        Issue(E_DUPLICATE, "такая запись уже есть в журнале")
                    )

        if canonical == "численный факт" and text.strip():
            if not _NUMBER_RE.search(text):
                issues.append(
                    Issue(
                        E_NUMERIC_NO_VALUE,
                        "метка «численный факт», но в тексте нет ни одного числа",
                    )
                )

        if (
            self._cfg_bool("verify_grounding", True)
            and text.strip()
            and window_ids
        ):
            window_text = "\n".join(
                str(getattr(block, "text", "") or "") for block in window
            )
            grounding_min = self._cfg_float("grounding_min", _DEFAULT_GROUNDING_MIN)
            score = _cosine(_trigram_counts(text), _trigram_counts(window_text))
            if score < grounding_min:
                issues.append(
                    Issue(
                        E_NOT_GROUNDED,
                        f"сходство с текстом окна слишком низкое: "
                        f"{score:.3f} < {grounding_min:.3f}",
                    )
                )
            missing = _missing_numbers(text, window_text)
            if missing:
                issues.append(
                    Issue(
                        E_NOT_GROUNDED,
                        f"чисел нет в окне: {', '.join(missing)}",
                    )
                )


def normalize_record_label(record: ModelRecord) -> str | None:
    """Convenience wrapper: canonical label of a record or ``None``."""

    return normalize_label(_as_text(record, "label"))


__all__ = [
    "E_BLOCK_NOT_CENTRAL",
    "E_BLOCK_UNKNOWN",
    "E_DUPLICATE",
    "E_INTERNAL",
    "E_LABEL",
    "E_NOT_GROUNDED",
    "E_NUMERIC_NO_VALUE",
    "E_SUMMARY_EMPTY",
    "E_SUMMARY_REFERENCE",
    "E_SUMMARY_TOO_LONG",
    "E_TEXT_EMPTY",
    "E_TEXT_REFERENCE",
    "E_TEXT_SHORT",
    "Issue",
    "ValidationResult",
    "Validator",
    "normalize_record_label",
]