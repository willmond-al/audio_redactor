"""Tests for the CSV redaction report."""

import csv
import io

from app.models import Redaction, RedactionLog
from app.report import CSV_HEADER, fmt_ts, to_csv


def _log(*names):
    return RedactionLog(
        job_id="0" * 32, filename="t.wav", duration=10.0, language="en",
        transcript="", settings={},
        redactions=[
            Redaction(text=n, entity_type="PERSON", score=0.876, start=1.5, end=2.25,
                      padded_start=1.425, padded_end=2.325)
            for n in names
        ],
    )


def test_fmt_ts():
    assert fmt_ts(0) == "00:00:00.000"
    assert fmt_ts(61.5) == "00:01:01.500"
    assert fmt_ts(3725.0004) == "01:02:05.000"


def test_csv_rows():
    rows = list(csv.reader(io.StringIO(to_csv(_log("John Smith", "O'Brien, Pat")))))
    assert rows[0] == CSV_HEADER
    assert rows[1] == ["1", "John Smith", "PERSON", "0.88", "00:00:01.500", "00:00:02.250",
                       "00:00:01.425", "00:00:02.325", "1.5", "2.25", "1.425", "2.325"]
    assert rows[2][1] == "O'Brien, Pat"  # comma survives quoting


def test_csv_empty_has_header_only():
    assert list(csv.reader(io.StringIO(to_csv(_log())))) == [CSV_HEADER]


def test_csv_neutralises_formulas():
    rows = list(csv.reader(io.StringIO(to_csv(_log("=HYPERLINK(1)")))))
    assert rows[1][1] == "'=HYPERLINK(1)"
