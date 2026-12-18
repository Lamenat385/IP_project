"""Group unplaced records into LLM-sized units for topic assignment.

See ``CONTRACT.md`` section 3 (``source/kb/units.py``).
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from .schema import DEFAULT_UNIT_CHUNK, Unit

__all__ = ["make_units"]


def _heading_of(record: dict) -> str:
    heading_path = record.get("heading_path") or []
    if isinstance(heading_path, str):
        try:
            parsed = json.loads(heading_path)
        except (TypeError, ValueError):
            parsed = [heading_path]
        heading_path = parsed if isinstance(parsed, list) else [heading_path]
    if isinstance(heading_path, (list, tuple)):
        for item in reversed(heading_path):
            if item is not None and str(item).strip():
                return str(item)
    return ""


def _samples(chunk: Sequence[dict]) -> tuple[str, ...]:
    summaries: list[str] = []
    for record in chunk:
        summary = record.get("summary")
        if not isinstance(summary, str):
            summary = "" if summary is None else str(summary)
        if summary and summary.strip():
            summaries.append(summary)
    if not summaries:
        return ()
    indices = [0, len(summaries) // 2, len(summaries) - 1]
    samples: list[str] = []
    for index in indices:
        summary = summaries[index]
        if summary not in samples:
            samples.append(summary)
    return tuple(samples)


def make_units(
    records: Sequence[dict], *, chunk_size: int = DEFAULT_UNIT_CHUNK
) -> list[Unit]:
    """Split ``records`` into ordered :class:`Unit` windows.

    Input has the shape of :meth:`Store.unplaced_records`. Consecutive records
    with the same ``(journal_id, doc, heading)`` — where ``heading`` is the
    last non-empty element of ``heading_path`` — form a run; every run is cut
    into windows of ``chunk_size`` records. Records without a heading group by
    ``(journal_id, doc)``. Unit order matches input order.
    """

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not records:
        return []

    runs: list[list[dict]] = []
    current_key: tuple[Any, str, str] | None = None
    current_run: list[dict] = []
    for record in records:
        key = (
            record.get("journal_id"),
            str(record.get("doc") or ""),
            _heading_of(record),
        )
        if key != current_key:
            if current_run:
                runs.append(current_run)
            current_key = key
            current_run = [record]
        else:
            current_run.append(record)
    if current_run:
        runs.append(current_run)

    units: list[Unit] = []
    for run in runs:
        for start in range(0, len(run), chunk_size):
            chunk = run[start:start + chunk_size]
            first = chunk[0]
            unit_id = f"U{len(units) + 1:06d}"
            units.append(
                Unit(
                    unit_id=unit_id,
                    doc=str(first.get("doc") or ""),
                    heading=_heading_of(first),
                    record_uids=tuple(str(rec["uid"]) for rec in chunk),
                    samples=_samples(chunk),
                )
            )
    return units
