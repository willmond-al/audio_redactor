"""In-memory job tracking and progress reporting.

Jobs run one at a time on a single background worker thread: the models are
large, CPU-bound and not safe to share across concurrent calls. Status lives in
memory; finished results are also on disk (log.json), so a finished job can
still be served after a restart.
"""

from __future__ import annotations

import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Callable, Dict, Iterator, Optional

from .models import JobStatus

# (stage key, label, share of the overall bar). Fractions sum to 1.
STAGES = [
    ("loading", "Loading models", 0.05),
    ("transcribing", "Transcribing speech", 0.65),
    ("aligning", "Aligning words to timestamps", 0.15),
    ("detecting", "Detecting names", 0.10),
    ("muting", "Muting names and writing audio", 0.05),
]
_LABELS = {k: label for k, label, _ in STAGES}
_START = {}
_acc = 0.0
for _k, _, _w in STAGES:
    _START[_k] = (_acc, _w)
    _acc += _w

# Called by the pipeline: progress(stage, fraction_of_stage_or_None)
ProgressFn = Callable[[str, Optional[float]], None]

executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="redact")
_jobs: Dict[str, JobStatus] = {}
_lock = threading.Lock()


def create(job_id: str, filename: str) -> JobStatus:
    status = JobStatus(job_id=job_id, filename=filename, state="queued",
                       stage="queued", stage_label="Waiting for earlier jobs to finish",
                       progress=0.0)
    with _lock:
        _jobs[job_id] = status
    return status


def get(job_id: str) -> Optional[JobStatus]:
    with _lock:
        s = _jobs.get(job_id)
        return s.model_copy() if s else None


def update(job_id: str, **fields) -> None:
    with _lock:
        s = _jobs[job_id]
        _jobs[job_id] = s.model_copy(update=fields)


def reporter(job_id: str) -> ProgressFn:
    """Map per-stage progress onto one overall 0..1 bar."""

    def report(stage: str, fraction: Optional[float] = None) -> None:
        start, width = _START[stage]
        overall = start + width * min(max(fraction or 0.0, 0.0), 1.0)
        update(job_id, state="running", stage=stage, stage_label=_LABELS[stage],
               stage_progress=fraction, progress=round(overall, 4))

    return report


# --- capture WhisperX's "Progress: 42.00%..." prints -----------------------

_PROGRESS_RE = re.compile(r"Progress:\s*([\d.]+)%")


class _ThreadTee:
    """sys.stdout replacement that also hands text written by selected threads
    to a callback. Everything still reaches the real stdout."""

    def __init__(self, real):
        self._real = real
        self._listeners: Dict[int, Callable[[str], None]] = {}

    def write(self, s):
        cb = self._listeners.get(threading.get_ident())
        if cb:
            try:
                cb(s)
            except Exception:
                pass
        return self._real.write(s)

    def __getattr__(self, name):
        return getattr(self._real, name)


@contextmanager
def capture_percent(on_fraction: Callable[[float], None]) -> Iterator[None]:
    """While active, 'Progress: x%' lines printed on this thread call on_fraction(x/100)."""
    if not isinstance(sys.stdout, _ThreadTee):
        sys.stdout = _ThreadTee(sys.stdout)
    tee = sys.stdout
    ident = threading.get_ident()

    def listen(text: str) -> None:
        for m in _PROGRESS_RE.finditer(text):
            on_fraction(float(m.group(1)) / 100)

    tee._listeners[ident] = listen
    try:
        yield
    finally:
        tee._listeners.pop(ident, None)
