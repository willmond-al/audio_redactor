"""Human-readable exports of a redaction log."""

from __future__ import annotations

import csv
import io

from .models import RedactionLog, TextRedactionLog

CSV_HEADER = [
    "#",
    "Redacted text",
    "Entity type",
    "Score",
    "Spoken start",
    "Spoken end",
    "Muted start",
    "Muted end",
    "Spoken start (s)",
    "Spoken end (s)",
    "Muted start (s)",
    "Muted end (s)",
]


def fmt_ts(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _safe(text: str) -> str:
    """Stop spreadsheet apps from treating transcript text as a formula."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def to_csv(log: RedactionLog) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CSV_HEADER)
    for i, r in enumerate(log.redactions, 1):
        w.writerow([
            i,
            _safe(r.text),
            r.entity_type,
            f"{r.score:.2f}",
            fmt_ts(r.start),
            fmt_ts(r.end),
            fmt_ts(r.padded_start),
            fmt_ts(r.padded_end),
            r.start,
            r.end,
            r.padded_start,
            r.padded_end,
        ])
    return buf.getvalue()


TEXT_CSV_HEADER = [
    "#", "Redacted text", "Entity type", "Score", "Line", "Column", "Start char", "End char",
]


def text_to_csv(log: TextRedactionLog) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(TEXT_CSV_HEADER)
    for i, r in enumerate(log.redactions, 1):
        w.writerow([i, _safe(r.text), r.entity_type, f"{r.score:.2f}",
                    r.line, r.column, r.start, r.end])
    return buf.getvalue()
