"""Runtime configuration, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # Whisper / WhisperX
    whisper_model: str = _env("WHISPER_MODEL", "large-v2")
    device: str = _env("DEVICE", "cpu")  # "cuda" if available
    compute_type: str = _env("COMPUTE_TYPE", "int8")  # "float16" on GPU
    # Segments decoded per batch. On CPU, small batches cost little speed and
    # give regular progress updates; 16 would finish a 5-minute file in one batch.
    batch_size: int = int(_env("WHISPER_BATCH_SIZE", "16" if _env("DEVICE", "cpu") == "cuda" else "4"))
    # CPU threads for Whisper (WhisperX defaults to 4, which leaves most cores idle).
    threads: int = int(_env("WHISPER_THREADS", str(min(8, os.cpu_count() or 4))))
    language: str | None = os.environ.get("WHISPER_LANGUAGE")  # None = auto-detect

    # NER: "spacy" (en_core_web_trf) or "transformers" (BERT NER via Presidio)
    ner_backend: str = _env("NER_BACKEND", "spacy")
    spacy_model: str = _env("SPACY_MODEL", "en_core_web_trf")
    hf_ner_model: str = _env("HF_NER_MODEL", "dslim/bert-base-NER")
    ner_score_threshold: float = float(_env("NER_SCORE_THRESHOLD", "0.5"))
    # What to redact. PERSON comes from the NER model; STREET_ADDRESS and
    # UK_POSTCODE from app/recognizers.py. Any other Presidio entity also works.
    entities: tuple[str, ...] = tuple(
        e.strip() for e in _env("REDACT_ENTITIES", "PERSON,STREET_ADDRESS,UK_POSTCODE").split(",") if e.strip()
    )

    # Redaction
    padding_ms: int = int(_env("REDACT_PADDING_MS", "75"))
    fade_ms: int = int(_env("REDACT_FADE_MS", "10"))
    # Also mute the pause either side of a redaction, up to this long. Catches
    # speech the aligner missed (it can't place digits, e.g. in postcodes).
    gap_fill_ms: int = int(_env("REDACT_GAP_FILL_MS", "1000"))

    # Storage for processed jobs
    jobs_dir: Path = field(default_factory=lambda: Path(_env("JOBS_DIR", "./jobs")).resolve())
    max_upload_mb: int = int(_env("MAX_UPLOAD_MB", "200"))
    max_text_mb: int = int(_env("MAX_TEXT_MB", "10"))

    cors_origins: tuple[str, ...] = tuple(
        _env("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    )


settings = Settings()
