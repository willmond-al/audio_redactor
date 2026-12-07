"""Stage 1: Whisper transcription + forced word alignment via WhisperX."""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .config import settings
from .models import Word

log = logging.getLogger("audio_redactor")


def _vad_safe_globals() -> list:
    """Types inside WhisperX's bundled pyannote VAD checkpoint.

    PyTorch >= 2.6 loads checkpoints with weights_only=True, which rejects any
    class not on an allowlist. Rather than turning that check off, allow just
    the types this one checkpoint (shipped inside the whisperx package) needs.
    """
    import collections
    import typing

    import torch
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode
    from pyannote.audio.core.model import Introspection
    from pyannote.audio.core.task import Problem, Resolution, Specifications

    return [
        ListConfig, ContainerMetadata, Metadata, AnyNode,
        typing.Any, list, dict, int, collections.defaultdict,
        torch.torch_version.TorchVersion,
        Introspection, Specifications, Problem, Resolution,
    ]


@lru_cache(maxsize=1)
def _asr_model():
    import torch
    import whisperx

    log.info("Loading Whisper model '%s' on %s (%d threads)...",
             settings.whisper_model, settings.device, settings.threads)
    with torch.serialization.safe_globals(_vad_safe_globals()):
        return whisperx.load_model(
            settings.whisper_model,
            settings.device,
            compute_type=settings.compute_type,
            language=settings.language,
            threads=settings.threads,
        )


@lru_cache(maxsize=4)
def _align_model(language_code: str):
    import whisperx

    log.info("Loading alignment model for '%s'...", language_code)
    return whisperx.load_align_model(language_code=language_code, device=settings.device)


def _noop(stage: str, fraction: Optional[float] = None) -> None:
    pass


def transcribe(
    path: Path, progress: Callable[[str, Optional[float]], None] = _noop
) -> Tuple[List[Word], Optional[str]]:
    """Return word-level timestamps and the detected language.

    progress(stage, fraction) is called as work advances: stages are
    "loading", "transcribing" and "aligning".
    """
    import whisperx

    from .jobs import capture_percent

    progress("loading", None)
    audio = whisperx.load_audio(str(path))
    model = _asr_model()

    t = time.perf_counter()
    log.info("[1/3] Transcribing %.1f s of audio (progress below is per speech segment)...",
             len(audio) / whisperx.audio.SAMPLE_RATE)
    progress("transcribing", 0.0)
    with capture_percent(lambda f: progress("transcribing", f)):
        result = model.transcribe(audio, batch_size=settings.batch_size, print_progress=True)
    language = result.get("language") or settings.language or "en"
    log.info("[1/3] Transcription done in %.1f s (%d segments)",
             time.perf_counter() - t, len(result["segments"]))

    progress("aligning", None)
    model_a, metadata = _align_model(language)
    t = time.perf_counter()
    log.info("[1/3] Aligning words to timestamps...")
    progress("aligning", 0.0)
    with capture_percent(lambda f: progress("aligning", f)):
        aligned = whisperx.align(
            result["segments"], model_a, metadata, audio, settings.device,
            return_char_alignments=False, print_progress=True,
        )
    log.info("[1/3] Alignment done in %.1f s", time.perf_counter() - t)

    raw = [w for seg in aligned["segments"] for w in seg.get("words", [])]
    return fill_missing_timestamps(raw), language


def fill_missing_timestamps(raw_words: list) -> List[Word]:
    """WhisperX leaves some tokens (e.g. numerals) without timestamps.

    Borrow the boundaries of the nearest timed neighbours so every word can be
    mapped back to audio. Erring wide is fine: we'd rather over-mute than leak.
    """
    words: List[Word] = []
    n = len(raw_words)
    for i, w in enumerate(raw_words):
        text = str(w.get("word", "")).strip()
        if not text:
            continue
        start, end = w.get("start"), w.get("end")
        if start is None:
            prev_end = next(
                (raw_words[j]["end"] for j in range(i - 1, -1, -1) if raw_words[j].get("end") is not None),
                0.0,
            )
            start = prev_end
        if end is None:
            next_start = next(
                (raw_words[j]["start"] for j in range(i + 1, n) if raw_words[j].get("start") is not None),
                None,
            )
            end = next_start if next_start is not None else start + 0.5
        words.append(Word(text=text, start=float(start), end=float(max(end, start)), score=w.get("score")))
    return words
