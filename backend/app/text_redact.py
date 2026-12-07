"""Redact names, street addresses and postcodes in a text file."""

from __future__ import annotations

import bisect
import logging
import time
from typing import List, Sequence, Tuple

from . import ner
from .config import settings
from .models import TextRedaction, TextRedactionLog

log = logging.getLogger("audio_redactor")

# What each entity type is replaced with in the redacted text.
LABELS = {"PERSON": "NAME", "STREET_ADDRESS": "ADDRESS", "UK_POSTCODE": "POSTCODE"}


class NotTextError(ValueError):
    pass


def decode(data: bytes) -> str:
    """Decode an uploaded file as text: UTF-8 (with or without BOM), else Windows-1252."""
    if b"\x00" in data:
        raise NotTextError("This doesn't look like a text file (it contains binary data).")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("cp1252")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def label(entity_type: str) -> str:
    return f"[{LABELS.get(entity_type, entity_type)}]"


def apply(text: str, redactions: Sequence[TextRedaction]) -> str:
    """Replace each redacted span with its label. Overlapping spans are merged and
    take the label of the longest span in the group."""
    groups: List[Tuple[int, int, TextRedaction]] = []  # (start, end, longest)
    for r in sorted(redactions, key=lambda r: (r.start, -r.end)):
        if groups and r.start < groups[-1][1]:
            s, e, longest = groups[-1]
            if r.end - r.start > longest.end - longest.start:
                longest = r
            groups[-1] = (s, max(e, r.end), longest)
        else:
            groups.append((r.start, r.end, r))

    out, pos = [], 0
    for s, e, longest in groups:
        out.append(text[pos:s])
        out.append(label(longest.entity_type))
        pos = e
    out.append(text[pos:])
    return "".join(out)


def run(job_id: str, text: str, filename: str) -> Tuple[TextRedactionLog, str]:
    t = time.perf_counter()
    log.info("Text job %s: '%s' (%d chars). Detecting names, addresses and postcodes...",
             job_id[:8], filename, len(text))

    line_starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
    redactions = []
    for ent in ner.find_entities(text):
        line = bisect.bisect_right(line_starts, ent.start)  # 1-based
        redactions.append(TextRedaction(
            text=ent.text, entity_type=ent.entity_type, score=round(ent.score, 4),
            start=ent.start, end=ent.end, line=line, column=ent.start - line_starts[line - 1] + 1,
        ))

    redacted = apply(text, redactions)
    log.info("Text job %s: %d item(s) redacted in %.1f s",
             job_id[:8], len(redactions), time.perf_counter() - t)

    result = TextRedactionLog(
        job_id=job_id,
        filename=filename,
        char_count=len(text),
        line_count=len(line_starts),
        redactions=redactions,
        settings={
            "ner_backend": settings.ner_backend,
            "entities": list(settings.entities),
            "labels": {e: label(e) for e in settings.entities},
        },
    )
    return result, redacted
