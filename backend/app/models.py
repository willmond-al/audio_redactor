"""Shared data types for the pipeline and API."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel


class Word(BaseModel):
    text: str
    start: float  # seconds
    end: float  # seconds
    score: Optional[float] = None


class Redaction(BaseModel):
    text: str  # the entity as detected, e.g. "John Smith"
    entity_type: str
    score: float
    start: float  # aligned word start (s)
    end: float  # aligned word end (s)
    padded_start: float  # actual muted range start (s)
    padded_end: float  # actual muted range end (s)


class RedactionLog(BaseModel):
    job_id: str
    filename: str
    duration: float
    language: Optional[str]
    transcript: str
    redactions: List[Redaction]
    settings: dict


class RedactResponse(RedactionLog):
    audio_url: str
    log_url: str
    csv_url: str


class JobStatus(BaseModel):
    job_id: str
    filename: str
    state: Literal["queued", "running", "done", "error"]
    stage: str  # queued | loading | transcribing | aligning | detecting | muting | done | error
    stage_label: str
    progress: float  # overall, 0..1
    stage_progress: Optional[float] = None  # 0..1 within the current stage, if known
    error: Optional[str] = None
    result: Optional[RedactResponse] = None  # set when state == "done"


class JobCreated(BaseModel):
    job_id: str
    status_url: str


# --- text files ---------------------------------------------------------------


class TextRedaction(BaseModel):
    text: str  # the original text that was replaced
    entity_type: str
    score: float
    start: int  # char offset in the original text
    end: int
    line: int  # 1-based
    column: int  # 1-based


class TextRedactionLog(BaseModel):
    job_id: str
    filename: str
    char_count: int
    line_count: int
    redactions: List[TextRedaction]
    settings: dict


class TextRedactResponse(TextRedactionLog):
    redacted_text: str
    text_url: str
    log_url: str
    csv_url: str
