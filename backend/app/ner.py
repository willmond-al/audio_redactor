"""Stage 2: named-entity recognition with Microsoft Presidio.

Presidio wraps either spaCy's transformer pipeline (en_core_web_trf) or a
Hugging Face BERT NER model, selected by settings.ner_backend. That finds
PERSON; STREET_ADDRESS and UK_POSTCODE come from recognizers.py.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator, List, Sequence, Tuple

from .config import settings
from .models import Word


@dataclass
class EntitySpan:
    entity_type: str
    start: int  # char offset in transcript
    end: int
    score: float
    text: str


@lru_cache(maxsize=1)
def _analyzer():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    if settings.ner_backend == "transformers":
        config = {
            "nlp_engine_name": "transformers",
            "models": [{
                "lang_code": "en",
                # spaCy model is used only for tokenisation/lemmas
                "model_name": {"spacy": "en_core_web_sm", "transformers": settings.hf_ner_model},
            }],
        }
    else:
        config = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": settings.spacy_model}],
        }

    from .recognizers import all_recognizers

    nlp_engine = NlpEngineProvider(nlp_configuration=config).create_engine()
    engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    for recognizer in all_recognizers():
        engine.registry.add_recognizer(recognizer)
    return engine


def build_transcript(words: Sequence[Word]) -> Tuple[str, List[Tuple[int, int]]]:
    """Join words with spaces and record each word's (start, end) char offsets."""
    parts: List[str] = []
    offsets: List[Tuple[int, int]] = []
    pos = 0
    for w in words:
        if parts:
            pos += 1  # space separator
        offsets.append((pos, pos + len(w.text)))
        parts.append(w.text)
        pos += len(w.text)
    return " ".join(parts), offsets


# Audio jobs and text requests run on different threads; spaCy pipelines
# aren't guaranteed thread-safe, so only one analysis runs at a time.
_lock = threading.Lock()

CHUNK_CHARS = 20_000  # keeps the transformer's memory use bounded on long files


def _chunks(text: str, max_len: int = CHUNK_CHARS) -> Iterator[Tuple[int, str]]:
    """(offset, chunk) pieces of text, split at line breaks (or spaces) where possible."""
    pos = 0
    while pos < len(text):
        end = min(pos + max_len, len(text))
        if end < len(text):
            cut = text.rfind("\n", pos, end)
            if cut <= pos:
                cut = text.rfind(" ", pos, end)
            if cut > pos:
                end = cut + 1
        yield pos, text[pos:end]
        pos = end


def find_entities(text: str) -> List[EntitySpan]:
    analyzer = _analyzer()
    spans: List[EntitySpan] = []
    with _lock:
        for offset, chunk in _chunks(text):
            for r in analyzer.analyze(
                text=chunk,
                language="en",
                entities=list(settings.entities),
                score_threshold=settings.ner_score_threshold,
            ):
                s, e = offset + r.start, offset + r.end
                spans.append(EntitySpan(r.entity_type, s, e, float(r.score), text[s:e]))
    return sorted(spans, key=lambda x: (x.start, -x.end))
