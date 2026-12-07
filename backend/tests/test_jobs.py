"""Background job flow and progress reporting, with the ML stages stubbed out."""

import io
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app import jobs, main, ner, transcribe
from app.config import settings
from app.models import Word
from app.ner import EntitySpan


def test_capture_percent_only_sees_own_thread(capsys):
    seen, other = [], []
    with jobs.capture_percent(seen.append):
        print("Progress: 25.00%...")
        t = threading.Thread(target=lambda: print("Progress: 99.00%..."))
        t.start(); t.join()
        print("Progress: 50.00%...")
    print("Progress: 75.00%...")  # after the block: ignored
    assert seen == [0.25, 0.5]
    assert "Progress: 25.00%" in capsys.readouterr().out  # still reaches the terminal


def test_reporter_maps_stages_onto_one_bar():
    jobs.create("a" * 32, "x.wav")
    report = jobs.reporter("a" * 32)
    values = []
    for stage, frac in [("loading", None), ("transcribing", 0.0), ("transcribing", 0.5),
                        ("transcribing", 1.0), ("aligning", 1.0), ("detecting", None),
                        ("muting", None)]:
        report(stage, frac)
        values.append(jobs.get("a" * 32).progress)
    assert values == sorted(values)  # never goes backwards
    assert 0 <= values[0] and values[-1] <= 1


@pytest.fixture
def client(tmp_path, monkeypatch):
    old_dir = settings.jobs_dir
    object.__setattr__(settings, "jobs_dir", tmp_path)  # Settings is a frozen dataclass
    words = [Word(text=t, start=s, end=s + 0.3) for t, s in
             [("Hello", 0.1), ("John", 0.5), ("Smith", 0.9), ("here", 1.3)]]

    def fake_transcribe(path, progress=transcribe._noop):
        progress("loading")
        with jobs.capture_percent(lambda f: progress("transcribing", f)):
            print("Progress: 100.00%...")
        progress("aligning", 1.0)
        return words, "en"

    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    monkeypatch.setattr(ner, "find_entities", lambda text: [
        EntitySpan(entity_type="PERSON", start=text.index("John"),
                   end=text.index("Smith") + 5, score=0.9, text="John Smith")])
    yield TestClient(main.app)
    object.__setattr__(settings, "jobs_dir", old_dir)


def _wav(seconds=2.0, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, np.random.uniform(-0.5, 0.5, int(sr * seconds)).astype("float32"), sr, format="WAV")
    buf.seek(0)
    return buf


def _wait(client, url, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get(url).json()
        if s["state"] in ("done", "error"):
            return s
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_job_runs_in_background_and_reports_result(client):
    r = client.post("/api/redact", files={"file": ("t.wav", _wav(), "audio/wav")})
    assert r.status_code == 202
    status = _wait(client, r.json()["status_url"])
    assert status["state"] == "done" and status["progress"] == 1.0
    res = status["result"]
    assert [x["text"] for x in res["redactions"]] == ["John Smith"]
    for key in ("audio_url", "log_url", "csv_url"):
        assert client.get(res[key]).status_code == 200


def test_unreadable_audio_reports_error(client):
    r = client.post("/api/redact", files={"file": ("bad.wav", io.BytesIO(b"not audio"), "audio/wav")})
    status = _wait(client, r.json()["status_url"])
    assert status["state"] == "error"
    assert status["error"].startswith("Could not process audio")


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/" + "f" * 32).status_code == 404
