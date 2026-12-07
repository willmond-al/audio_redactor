"""Orchestrates transcription -> NER -> redaction for one uploaded file."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

import soundfile as sf

from . import ner, redact, transcribe
from .config import settings
from .models import RedactionLog

log = logging.getLogger("audio_redactor")


def run(
    job_id: str,
    input_path: Path,
    output_path: Path,
    filename: str,
    padding_ms: Optional[int] = None,
    progress: Callable[[str, Optional[float]], None] = transcribe._noop,
) -> RedactionLog:
    padding_ms = settings.padding_ms if padding_ms is None else padding_ms

    # Read with float32 so fades are smooth; preserve original subtype on write.
    info = sf.info(str(input_path))
    samples, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
    duration = samples.shape[0] / sr
    started = time.perf_counter()
    log.info("Job %s: '%s' (%.1f s, %d Hz, %d ch)", job_id[:8], filename, duration, sr, samples.shape[1])

    # 1. Transcribe + align
    words, language = transcribe.transcribe(input_path, progress)

    # 2. NER on the reconstructed transcript
    progress("detecting", None)
    t = time.perf_counter()
    log.info("[2/3] Detecting names, addresses and postcodes in %d words...", len(words))
    transcript, offsets = ner.build_transcript(words)
    entities = ner.find_entities(transcript) if transcript else []
    log.info("[2/3] Found %d item(s) to redact in %.1f s", len(entities), time.perf_counter() - t)

    # 3. Map to timestamps and mute
    progress("muting", None)
    redactions = redact.entities_to_redactions(
        entities, words, offsets, padding_s=padding_ms / 1000, duration=duration,
        gap_fill_s=settings.gap_fill_ms / 1000,
    )
    muted = redact.mute(
        samples, sr,
        [(r.padded_start, r.padded_end) for r in redactions],
        fade_s=settings.fade_ms / 1000,
    )
    sf.write(str(output_path), muted, sr, subtype=info.subtype, format="WAV")
    log.info("[3/3] Muted %d range(s). Job %s finished in %.1f s",
             len(redactions), job_id[:8], time.perf_counter() - started)

    return RedactionLog(
        job_id=job_id,
        filename=filename,
        duration=round(duration, 3),
        language=language,
        transcript=transcript,
        redactions=redactions,
        settings={
            "whisper_model": settings.whisper_model,
            "ner_backend": settings.ner_backend,
            "padding_ms": padding_ms,
            "fade_ms": settings.fade_ms,
            "gap_fill_ms": settings.gap_fill_ms,
            "entities": list(settings.entities),
        },
    )
