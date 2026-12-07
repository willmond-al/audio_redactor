"""Text-file redaction. The NER model is stubbed; the address/postcode recognizers are real."""

import csv
import io

import pytest
from fastapi.testclient import TestClient

from app import main, ner, text_redact
from app.config import settings
from app.models import TextRedaction
from app.ner import EntitySpan, _chunks
from app.recognizers import find_addresses, find_postcodes


def _r(text, sub, etype, score=0.9):
    s = text.index(sub)
    return TextRedaction(text=sub, entity_type=etype, score=score, start=s, end=s + len(sub),
                         line=1, column=s + 1)


def test_apply_replaces_with_labels():
    text = "Hi John Smith, see you at 22 Baker Street, NW1 6XE."
    out = text_redact.apply(text, [_r(text, "John Smith", "PERSON"),
                                   _r(text, "22 Baker Street", "STREET_ADDRESS"),
                                   _r(text, "NW1 6XE", "UK_POSTCODE")])
    assert out == "Hi [NAME], see you at [ADDRESS], [POSTCODE]."


def test_apply_merges_overlaps_using_longest_label():
    text = "at Mr Green Close now"
    out = text_redact.apply(text, [_r(text, "Green", "PERSON"),
                                   _r(text, "Mr Green Close", "STREET_ADDRESS")])
    assert out == "at [ADDRESS] now"


def test_decode():
    assert text_redact.decode("café".encode("utf-8-sig")) == "café"
    assert text_redact.decode("café".encode("cp1252")) == "café"
    with pytest.raises(text_redact.NotTextError):
        text_redact.decode(b"RIFF\x00\x00WAVE")


def test_chunks_cover_text_exactly_and_split_on_lines():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    pieces = list(_chunks(text, max_len=500))
    assert "".join(p for _, p in pieces) == text
    assert all(text[o:o + len(p)] == p for o, p in pieces)
    assert all(p.endswith("\n") for _, p in pieces[:-1])


def _fake_find_entities(text):
    """Real address/postcode recognizers + a stub PERSON detector."""
    spans = [EntitySpan("STREET_ADDRESS", s, e, 0.8, text[s:e]) for s, e, _ in find_addresses(text)]
    spans += [EntitySpan("UK_POSTCODE", s, e, 0.85, text[s:e]) for s, e, _ in find_postcodes(text)]
    for name in ("John Smith", "Sarah"):
        i = text.find(name)
        if i >= 0:
            spans.append(EntitySpan("PERSON", i, i + len(name), 0.85, name))
    return sorted(spans, key=lambda x: x.start)


@pytest.fixture
def client(tmp_path, monkeypatch):
    old_dir = settings.jobs_dir
    object.__setattr__(settings, "jobs_dir", tmp_path)
    monkeypatch.setattr(ner, "find_entities", _fake_find_entities)
    yield TestClient(main.app)
    object.__setattr__(settings, "jobs_dir", old_dir)


def test_endpoint_redacts_and_serves_downloads(client):
    original = "Call notes\r\nSpoke to John Smith.\r\nAddress: Flat 4, 17 Rosebery Avenue, EC1R 4TN\r\n"
    r = client.post("/api/redact-text", files={"file": ("notes.txt", original.encode(), "text/plain")})
    assert r.status_code == 200
    body = r.json()
    assert body["redacted_text"] == "Call notes\r\nSpoke to [NAME].\r\nAddress: [ADDRESS], [POSTCODE]\r\n"
    assert [(x["entity_type"], x["line"], x["column"]) for x in body["redactions"]] == [
        ("PERSON", 2, 10), ("STREET_ADDRESS", 3, 10), ("UK_POSTCODE", 3, 38)]

    txt = client.get(body["text_url"])
    assert txt.status_code == 200 and "attachment" in txt.headers["content-disposition"]
    assert txt.content.decode() == body["redacted_text"]  # CRLF line endings preserved

    assert client.get(body["log_url"]).json()["redactions"] == body["redactions"]
    rows = list(csv.reader(io.StringIO(client.get(body["csv_url"]).content.decode("utf-8-sig"))))
    assert rows[1][:6] == ["1", "John Smith", "PERSON", "0.85", "2", "10"]

    # Text jobs aren't audio jobs.
    job = body["job_id"]
    assert client.get(f"/api/jobs/{job}/audio").status_code == 404
    assert client.get(f"/api/jobs/{job}/log").status_code == 404


def test_endpoint_rejects_binary_and_empty(client):
    r = client.post("/api/redact-text", files={"file": ("a.wav", b"RIFF\x00\x00", "audio/wav")})
    assert r.status_code == 415
    r = client.post("/api/redact-text", files={"file": ("a.txt", b"  \n", "text/plain")})
    assert r.status_code == 422
