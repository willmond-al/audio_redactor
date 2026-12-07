"""Unit tests for the parts of the pipeline that don't need ML models."""

import numpy as np

from app.models import Word
from app.ner import EntitySpan, build_transcript
from app.redact import build_gain, entities_to_redactions, merge_intervals, mute
from app.transcribe import fill_missing_timestamps


def test_build_transcript_offsets():
    words = [Word(text="hi", start=0, end=0.2), Word(text="John", start=0.3, end=0.6)]
    text, offsets = build_transcript(words)
    assert text == "hi John"
    assert [text[s:e] for s, e in offsets] == ["hi", "John"]


def test_entity_maps_to_word_span_with_padding():
    words = [
        Word(text="call", start=0.0, end=0.3),
        Word(text="John", start=0.4, end=0.7),
        Word(text="Smith", start=0.75, end=1.1),
        Word(text="now", start=1.2, end=1.4),
    ]
    text, offsets = build_transcript(words)
    ent = EntitySpan("PERSON", text.index("John"), text.index("Smith") + 5, 0.9, "John Smith")
    [r] = entities_to_redactions([ent], words, offsets, padding_s=0.05, duration=2.0)
    assert (r.start, r.end) == (0.4, 1.1)
    assert (r.padded_start, r.padded_end) == (0.35, 1.15)


def test_padding_clamped_to_bounds():
    words = [Word(text="Ann", start=0.01, end=0.3)]
    text, offsets = build_transcript(words)
    [r] = entities_to_redactions([EntitySpan("PERSON", 0, 3, 1.0, "Ann")], words, offsets, 0.1, 0.35)
    assert r.padded_start == 0.0 and r.padded_end == 0.35


def test_gap_fill_extends_into_pauses_but_not_past_neighbours():
    # The aligner squeezed "M11AE" into 16.02-16.35 though it was spoken ~15.9-16.9.
    words = [
        Word(text="Manchester,", start=15.02, end=15.72),
        Word(text="M11AE,", start=16.02, end=16.35),
        Word(text="Thanks.", start=17.37, end=17.99),
    ]
    text, offsets = build_transcript(words)
    ent = EntitySpan("UK_POSTCODE", text.index("M11AE"), text.index("M11AE") + 5, 0.85, "M11AE")
    [r] = entities_to_redactions([ent], words, offsets, padding_s=0.04, duration=18.0, gap_fill_s=1.0)
    assert (r.start, r.end) == (16.02, 16.35)
    assert (r.padded_start, r.padded_end) == (15.72, 17.35)  # end capped at 1 s past the word


def test_gap_fill_never_shrinks_padding():
    words = [Word(text="hi", start=0.0, end=0.5), Word(text="Ann", start=0.52, end=0.9),
             Word(text="bye", start=0.91, end=1.2)]
    text, offsets = build_transcript(words)
    [r] = entities_to_redactions([EntitySpan("PERSON", 3, 6, 1.0, "Ann")], words, offsets,
                                 padding_s=0.075, duration=2.0, gap_fill_s=1.0)
    assert (r.padded_start, r.padded_end) == (0.445, 0.975)


def test_merge_intervals():
    assert merge_intervals([(1, 2), (0, 0.5), (1.5, 3)]) == [(0, 0.5), (1, 3)]


def test_gain_silent_inside_and_fades_outside():
    sr = 1000
    gain = build_gain(1000, sr, [(0.4, 0.6)], fade_s=0.01)
    assert np.all(gain[400:600] == 0)
    assert gain[389] == 1.0 and gain[0] == 1.0 and gain[999] == 1.0
    assert 0 < gain[395] < 1 and 0 < gain[605] < 1
    assert np.all(np.diff(gain[390:400]) <= 0)  # monotonic fade-out


def test_mute_stereo_preserves_shape():
    sr = 1000
    x = np.ones((1000, 2), dtype=np.float32)
    y = mute(x, sr, [(0.1, 0.2)], fade_s=0.005)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert np.all(y[100:200] == 0) and np.all(y[500] == 1)


def test_fill_missing_timestamps():
    raw = [
        {"word": "is", "start": 0.0, "end": 0.2},
        {"word": "42"},  # whisperx often leaves numerals untimed
        {"word": "yes", "start": 0.8, "end": 1.0},
    ]
    words = fill_missing_timestamps(raw)
    assert (words[1].start, words[1].end) == (0.2, 0.8)
