"""FastAPI entrypoint.

Endpoints:
  POST /api/redact                 upload a WAV; starts a background job (202)
  GET  /api/jobs/{job_id}          job status: stage, progress, and the result when done
  GET  /api/jobs/{job_id}/audio    redacted WAV
  GET  /api/jobs/{job_id}/log      JSON redaction log
  GET  /api/jobs/{job_id}/log.csv  CSV redaction report

  POST /api/redact-text                 upload a text file; returns the redacted text + log
  GET  /api/text-jobs/{job_id}/text     redacted text file
  GET  /api/text-jobs/{job_id}/log      JSON redaction log
  GET  /api/text-jobs/{job_id}/log.csv  CSV redaction report
"""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from . import jobs, pipeline, report, text_redact
from .config import settings
from .models import (
    JobCreated, JobStatus, RedactionLog, RedactResponse, TextRedactionLog, TextRedactResponse,
)

# Uvicorn only configures its own loggers; give ours a handler so stage
# progress shows up in the server terminal.
_log = logging.getLogger("audio_redactor")
if not _log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s - %(message)s", "%H:%M:%S"))
    _log.addHandler(_h)
    _log.setLevel(logging.INFO)
    _log.propagate = False

app = FastAPI(title="Audio Redactor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _job_dir(job_id: str) -> Path:
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(404, "Unknown job")
    d = settings.jobs_dir / job_id
    if not d.is_dir():
        raise HTTPException(404, "Unknown job")
    return d


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


def _result(job_id: str, log: RedactionLog) -> RedactResponse:
    return RedactResponse(
        **log.model_dump(),
        audio_url=f"/api/jobs/{job_id}/audio",
        log_url=f"/api/jobs/{job_id}/log",
        csv_url=f"/api/jobs/{job_id}/log.csv",
    )


def _run_job(job_id: str, job_dir: Path, name: str, padding_ms: Optional[int]) -> None:
    """Runs on the single background worker thread."""
    try:
        log = pipeline.run(
            job_id, job_dir / "input.wav", job_dir / "redacted.wav", name, padding_ms,
            progress=jobs.reporter(job_id),
        )
        (job_dir / "log.json").write_text(log.model_dump_json(indent=2))
        jobs.update(job_id, state="done", stage="done", stage_label="Done",
                    progress=1.0, stage_progress=None, result=_result(job_id, log))
    except Exception as e:
        if isinstance(e, RuntimeError):  # soundfile raises RuntimeError on unreadable audio
            msg = f"Could not process audio: {e}"
        else:
            _log.exception("Job %s failed", job_id[:8])
            msg = f"Processing failed: {type(e).__name__}: {e}"
        shutil.rmtree(job_dir, ignore_errors=True)
        jobs.update(job_id, state="error", stage="error", stage_label="Failed", error=msg)


@app.post("/api/redact", response_model=JobCreated, status_code=202)
def redact_audio(
    file: UploadFile = File(...),
    padding_ms: Optional[int] = Query(None, ge=0, le=500),
) -> JobCreated:
    name = file.filename or "upload.wav"
    if not name.lower().endswith(".wav"):
        raise HTTPException(415, "Only .wav files are supported")

    job_id = uuid.uuid4().hex
    job_dir = settings.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / "input.wav"

    with input_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    if input_path.stat().st_size > settings.max_upload_mb * 1024 * 1024:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")

    jobs.create(job_id, name)
    jobs.executor.submit(_run_job, job_id, job_dir, name, padding_ms)
    return JobCreated(job_id=job_id, status_url=f"/api/jobs/{job_id}")


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
def get_status(job_id: str) -> JobStatus:
    status = jobs.get(job_id)
    if status:
        return status
    # Not in memory (e.g. the server restarted): a finished job is still on disk.
    log = get_log(job_id)
    return JobStatus(job_id=job_id, filename=log.filename, state="done", stage="done",
                     stage_label="Done", progress=1.0, result=_result(job_id, log))


@app.get("/api/jobs/{job_id}/audio")
def get_audio(job_id: str) -> FileResponse:
    path = _job_dir(job_id) / "redacted.wav"
    if not path.exists():
        raise HTTPException(404, "Audio not ready")
    return FileResponse(path, media_type="audio/wav", filename=f"redacted-{job_id[:8]}.wav")


@app.get("/api/jobs/{job_id}/log", response_model=RedactionLog)
def get_log(job_id: str) -> RedactionLog:
    path = _job_dir(job_id) / "log.json"
    if not path.exists():
        raise HTTPException(404, "Log not ready")
    return RedactionLog.model_validate_json(path.read_text())


@app.get("/api/jobs/{job_id}/log.csv")
def get_log_csv(job_id: str) -> Response:
    log = get_log(job_id)
    # Leading BOM so Excel opens non-ASCII names correctly.
    return Response(
        "\ufeff" + report.to_csv(log),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="redactions-{job_id[:8]}.csv"'},
    )


# --- text files ---------------------------------------------------------------


@app.post("/api/redact-text", response_model=TextRedactResponse)
def redact_text(file: UploadFile = File(...)) -> TextRedactResponse:
    """Redact a text file. Fast enough to answer directly, so no background job."""
    name = file.filename or "upload.txt"
    limit = settings.max_text_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File exceeds {settings.max_text_mb} MB")
    try:
        text = text_redact.decode(data)
    except text_redact.NotTextError as e:
        raise HTTPException(415, str(e)) from e
    if not text.strip():
        raise HTTPException(422, "The file is empty.")

    job_id = uuid.uuid4().hex
    job_dir = settings.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    log, redacted = text_redact.run(job_id, text, name)
    # newline="" keeps the file's own line endings (e.g. \r\n) unchanged.
    (job_dir / "redacted.txt").write_text(redacted, encoding="utf-8", newline="")
    # Different name from the audio log.json so the audio endpoints 404 on text jobs.
    (job_dir / "text_log.json").write_text(log.model_dump_json(indent=2))
    return TextRedactResponse(
        **log.model_dump(),
        redacted_text=redacted,
        text_url=f"/api/text-jobs/{job_id}/text",
        log_url=f"/api/text-jobs/{job_id}/log",
        csv_url=f"/api/text-jobs/{job_id}/log.csv",
    )


@app.get("/api/text-jobs/{job_id}/text")
def get_redacted_text(job_id: str) -> FileResponse:
    path = _job_dir(job_id) / "redacted.txt"
    if not path.exists():
        raise HTTPException(404, "Unknown text job")
    return FileResponse(path, media_type="text/plain; charset=utf-8",
                        filename=f"redacted-{job_id[:8]}.txt")


@app.get("/api/text-jobs/{job_id}/log", response_model=TextRedactionLog)
def get_text_log(job_id: str) -> TextRedactionLog:
    path = _job_dir(job_id) / "text_log.json"
    if not path.exists():
        raise HTTPException(404, "Unknown text job")
    return TextRedactionLog.model_validate_json(path.read_text())


@app.get("/api/text-jobs/{job_id}/log.csv")
def get_text_log_csv(job_id: str) -> Response:
    log = get_text_log(job_id)
    return Response(
        "\ufeff" + report.text_to_csv(log),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="redactions-{job_id[:8]}.csv"'},
    )
