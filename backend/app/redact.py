"""Stage 3: map entities to timestamps and mute the matching audio."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .models import Redaction, Word
from .ner import EntitySpan

Interval = Tuple[float, float]


def entities_to_redactions(
    entities: Sequence[EntitySpan],
    words: Sequence[Word],
    offsets: Sequence[Tuple[int, int]],
    padding_s: float,
    duration: float,
    gap_fill_s: float = 0.0,
) -> List[Redaction]:
    """Map each entity's char span to the aligned words it overlaps.

    The muted range is the words' span plus padding_s. With gap_fill_s > 0 it
    also extends into the pause before and after (up to the neighbouring
    words, at most gap_fill_s each side). The aligner can't place digits, so
    words like "M11AE" get squeezed timestamps; the part it missed sits in
    those pauses.
    """
    out: List[Redaction] = []
    for ent in entities:
        idx = [
            i for i, (cs, ce) in enumerate(offsets)
            if cs < ent.end and ce > ent.start  # char-span overlap
        ]
        if not idx:
            continue
        hit = [words[i] for i in idx]
        start = min(w.start for w in hit)
        end = max(w.end for w in hit)
        muted_start, muted_end = start - padding_s, end + padding_s
        if gap_fill_s > 0:
            prev_end = words[idx[0] - 1].end if idx[0] > 0 else 0.0
            next_start = words[idx[-1] + 1].start if idx[-1] + 1 < len(words) else duration
            muted_start = min(muted_start, max(prev_end, start - gap_fill_s))
            muted_end = max(muted_end, min(next_start, end + gap_fill_s))
        out.append(Redaction(
            text=ent.text,
            entity_type=ent.entity_type,
            score=round(ent.score, 4),
            start=round(start, 3),
            end=round(end, 3),
            padded_start=round(max(0.0, muted_start), 3),
            padded_end=round(min(duration, muted_end), 3),
        ))
    return out


def merge_intervals(intervals: Sequence[Interval]) -> List[Interval]:
    merged: List[List[float]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def build_gain(n_samples: int, sr: int, intervals: Sequence[Interval], fade_s: float) -> np.ndarray:
    """Per-sample gain: 0 inside intervals, short linear fades just outside them.

    Fades sit *outside* the muted range so the padded region is fully silent.
    """
    gain = np.ones(n_samples, dtype=np.float32)
    fade_n = max(0, int(round(fade_s * sr)))

    for s, e in merge_intervals(intervals):
        a = max(0, int(np.floor(s * sr)))
        b = min(n_samples, int(np.ceil(e * sr)))
        if b <= a:
            continue
        gain[a:b] = 0.0
        if fade_n:
            fa = max(0, a - fade_n)
            if a > fa:
                ramp = np.linspace(1.0, 0.0, a - fa, endpoint=False, dtype=np.float32)
                gain[fa:a] = np.minimum(gain[fa:a], ramp)
            fb = min(n_samples, b + fade_n)
            if fb > b:
                ramp = np.linspace(0.0, 1.0, fb - b, endpoint=False, dtype=np.float32)
                gain[b:fb] = np.minimum(gain[b:fb], ramp)
    return gain


def mute(samples: np.ndarray, sr: int, intervals: Sequence[Interval], fade_s: float) -> np.ndarray:
    """Return a copy of `samples` (shape [n] or [n, channels]) with intervals muted."""
    gain = build_gain(samples.shape[0], sr, intervals, fade_s)
    if samples.ndim == 2:
        gain = gain[:, None]
    return (samples * gain).astype(samples.dtype, copy=False)
