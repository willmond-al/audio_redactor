"""Custom Presidio recognizers for things spoken in a UK address.

Transcripts of speech don't look like typed text: a postcode may come out as
"SW1A 1AA", "sw1a1aa", "S W 1 A, 1 A A" or "SW one A one double A". These
recognizers are written for that.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from presidio_analyzer import EntityRecognizer, RecognizerResult

# ---------------------------------------------------------------- postcodes

# Full UK postcode without spaces (same position rules as Presidio's
# UkPostcodeRecognizer, which only matches typed-out codes and scores 0.1).
_POSTCODE = re.compile(
    r"GIR0AA"
    r"|[A-PR-UWYZ][0-9][ABCDEFGHJKPSTUW]?[0-9][ABD-HJLNP-UW-Z]{2}"
    r"|[A-PR-UWYZ][0-9]{2}[0-9][ABD-HJLNP-UW-Z]{2}"
    r"|[A-PR-UWYZ][A-HK-Y][0-9][ABEHMNPRVWXY]?[0-9][ABD-HJLNP-UW-Z]{2}"
    r"|[A-PR-UWYZ][A-HK-Y][0-9]{2}[0-9][ABD-HJLNP-UW-Z]{2}"
)

# Valid first half (outward code), then a digit and 1-3 more characters with at
# least one letter. Catches misheard codes such as "EC1R40N" (4TN heard as "40N").
_OUTWARD = (
    r"(?:[A-PR-UWYZ][0-9][ABCDEFGHJKPSTUW]?|[A-PR-UWYZ][0-9]{2}"
    r"|[A-PR-UWYZ][A-HK-Y][0-9][ABEHMNPRVWXY]?|[A-PR-UWYZ][A-HK-Y][0-9]{2})"
)
_POSTCODE_LOOSE = re.compile(rf"{_OUTWARD}[0-9](?=[A-Z0-9]*[A-Z])[A-Z0-9]{{1,3}}")

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "nought": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20",
}

# Apostrophes stay inside a token so "that's E1 6AN" can't become "SE1 6AN".
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)*")
_MAX_LEN = 8  # longest loose match without spaces (a valid code is at most 7)


def _can_be_postcode_part(word: str) -> bool:
    """Whisper writes postcode letters in capitals or attached to digits, so a
    lowercase word like "at" or "me" is ordinary speech, not part of a code."""
    return (
        len(word) == 1
        or word.isupper()
        or any(c.isdigit() for c in word)
        or word.lower() in _DIGIT_WORDS
    )


def _postcode_tokens(text: str) -> List[Tuple[Optional[str], int, int]]:
    """(normalised chars, start, end) per spoken token; 'double X' becomes 'XX'.

    Tokens that can't be part of a postcode get None.
    """
    raw = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(text)]
    out: List[Tuple[Optional[str], int, int]] = []
    i = 0
    while i < len(raw):
        word, s, e = raw[i]
        if word.lower() == "double" and i + 1 < len(raw):
            nxt, _, ne = raw[i + 1]
            nval = _DIGIT_WORDS.get(nxt.lower(), nxt.upper())
            if len(nval) == 1 and _can_be_postcode_part(nxt):
                out.append((nval * 2, s, ne))
                i += 2
                continue
        val = _DIGIT_WORDS.get(word.lower(), word.upper()) if _can_be_postcode_part(word) else None
        out.append((val, s, e))
        i += 1
    return out


def find_postcodes(text: str) -> List[Tuple[int, int, bool]]:
    """(start, end, exact) for UK postcodes, however they were split into words.

    exact is False for a loose match: a valid first half followed by something
    postcode-like that isn't a valid second half (usually a mishearing).
    """
    toks = _postcode_tokens(text)
    spans: List[Tuple[int, int, bool]] = []
    i = 0
    while i < len(toks):
        joined, exact, loose = "", None, None
        for j in range(i, len(toks)):
            if toks[j][0] is None:
                break
            joined += toks[j][0]
            if len(joined) > _MAX_LEN:
                break
            if len(joined) >= 5:
                # keep extending: prefer the longest match
                if len(joined) <= 7 and _POSTCODE.fullmatch(joined):
                    exact = j
                elif _POSTCODE_LOOSE.fullmatch(joined):
                    loose = j
        best = exact if exact is not None else loose
        if best is not None:
            spans.append((toks[i][1], toks[best][2], exact is not None))
            i = best + 1
        else:
            i += 1
    return spans


class SpokenUkPostcodeRecognizer(EntityRecognizer):
    ENTITY = "UK_POSTCODE"

    def __init__(self, score: float = 0.85, loose_score: float = 0.6):
        self.scores = (loose_score, score)
        super().__init__(supported_entities=[self.ENTITY], supported_language="en",
                         name="SpokenUkPostcodeRecognizer")

    def load(self) -> None:
        pass

    def analyze(self, text: str, entities: List[str], nlp_artifacts=None) -> List[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        return [
            RecognizerResult(self.ENTITY, s, e, self.scores[exact])
            for s, e, exact in find_postcodes(text)
        ]


# ---------------------------------------------------------- street addresses

_NUMBER_WORDS = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty"
    r"|seventy|eighty|ninety|hundred)"
)
# [ \t] rather than \s: in typed text an address shouldn't join onto the line
# above (e.g. "Kind regards\nHigh Street").
_SP = r"[ \t]+"
_DIGITS = r"\d{1,5}[A-Za-z]?(?:[ \t]?[-–/][ \t]?\d{1,5}[A-Za-z]?)?"  # 12, 12a, 22-24, 3/5
_NUMBER = rf"(?:{_DIGITS}|{_NUMBER_WORDS}(?:(?:{_SP}|-)(?:and{_SP})?{_NUMBER_WORDS}){{0,3}})"
_UNIT = rf"(?:[Ff]lat|[Aa]partment|[Aa]pt\.?|[Uu]nit|[Ss]uite|[Rr]oom|[Ff]loor){_SP}\w+,?{_SP}"

# UK thoroughfare words (based on the descriptors Royal Mail uses). A trailing
# "s" is allowed on each, so "Paddock" also covers "The Paddocks".
_STREET_TYPES = (
    "Street", "St", "Road", "Rd", "Avenue", "Ave", "Lane", "Ln", "Drive", "Dr", "Close",
    "Way", "Crescent", "Cres", "Place", "Pl", "Garden", "Terrace", "Court", "Ct", "Grove",
    "Mews", "Square", "Sq", "Hill", "Park", "Row", "Walk", "Parade", "Rise", "View",
    "Green", "Boulevard", "Vale", "Wharf", "Quay", "Embankment", "Circus", "Yard",
    "Approach", "Gate", "Alley", "Arcade", "Bank", "Bridge", "Broadway", "Brow",
    "Causeway", "Chase", "Circle", "Common", "Concourse", "Copse", "Corner", "Croft",
    "Cross", "Dale", "Dell", "Down", "Drove", "End", "Esplanade", "Field", "Fold",
    "Garth", "Glade", "Glebe", "Glen", "Grange", "Hey", "Heights", "Highway", "Hollow",
    "Lea", "Leys", "Loke", "Mall", "Mead", "Meadow", "Mount", "Nook", "Orchard",
    "Paddock", "Passage", "Path", "Pathway", "Pavement", "Precinct", "Promenade",
    "Quadrant", "Reach", "Retreat", "Ride", "Ridge", "Ring", "Side", "Spinney",
    "Steps", "Strand", "Throughway", "Trees", "Valley", "Villas", "Wood", "Wynd",
    "Muse",  # how Whisper often hears "Mews"
)
# These are rarely ordinary words, so they also match in lowercase after a
# capitalised name ("Baker street"), which Whisper sometimes produces.
_LOWERCASE_OK = ("street", "road", "avenue", "lane", "crescent", "terrace", "mews", "boulevard")

# Words that only ever name a street. Everything else in _STREET_TYPES is also
# ordinary English ("The End", "My Side"), so without a house number a match
# that starts with a word like "The" or "My" needs one of these.
_UNAMBIGUOUS = {
    "street", "st", "road", "rd", "avenue", "ave", "lane", "ln", "crescent", "cres",
    "terrace", "mews", "boulevard", "garden", "gardens", "embankment", "esplanade",
    "promenade", "wynd", "loke", "garth", "glebe", "spinney", "paddock", "paddocks",
    "close", "parade", "grove", "drive", "square", "sq", "villas", "cottages",
}
_DETERMINERS = {
    "the", "a", "an", "my", "your", "his", "her", "our", "their", "its", "this", "that",
    "these", "those", "no", "any", "some", "every", "each", "one", "what", "which",
}

# Named buildings. Words that are also common in non-address names ("Opera
# House", "Town Hall") only count with a flat/house number or a street after them.
_BUILDINGS_STANDALONE = (
    "Cottage", "Cottages", "Farm", "Farmhouse", "Rectory", "Vicarage", "Bungalow",
    "Mansions", "Barn", "Barns", "Oast",
)
_BUILDINGS_NEED_CONTEXT = (
    "House", "Hall", "Lodge", "Manor", "Mill", "Villa", "Buildings", "Tower", "Towers",
    "Apartments", "Flats", "Chambers", "Point", "Heights", "Place", "Grange", "Priory",
)


def _alts(words, plural: bool = False) -> str:
    words = sorted(set(words), key=len, reverse=True)
    return "(?:" + "|".join(words) + ")" + ("s?" if plural else "")


# Name words must be capitalised (Whisper capitalises proper nouns), which keeps
# ordinary phrases like "3 kids in the park" from matching.
# A lowercase "the" may lead ("12 the Paddocks"), as Whisper often writes it.
_CAP_WORD = rf"[A-Z][A-Za-z'’-]+{_SP}"
_NAME = rf"(?:the{_SP}(?:{_CAP_WORD}){{0,2}}|(?:{_CAP_WORD}){{1,3}})"
_STREET = re.compile(
    rf"\b(?P<unit>{_UNIT})?(?:(?P<num>{_NUMBER}),?{_SP})?"
    rf"(?P<name>{_NAME})(?P<type>{_alts(_STREET_TYPES, plural=True)}|{_alts(_LOWERCASE_OK)})\b"
)
_BUILDING = re.compile(
    rf"\b(?P<unit>{_UNIT})?(?:(?P<num>{_NUMBER}),?{_SP})?"
    rf"{_NAME}(?P<kind>{_alts(_BUILDINGS_STANDALONE + _BUILDINGS_NEED_CONTEXT)})\b"
)
_JOIN = re.compile(r",?[ \t]+")  # what may sit between a building name and its street


def find_addresses(text: str) -> List[Tuple[int, int, bool]]:
    """(start, end, specific) for street addresses and named buildings in text.

    specific is True when there's a house/flat number or a building + street,
    i.e. the match points at one property rather than just a street.
    """
    streets = []
    for m in _STREET.finditer(text):
        specific = bool(m.group("num") or m.group("unit"))
        first_word = m.group("name").split()[0].lower()
        if (not specific and first_word in _DETERMINERS
                and m.group("type").lower() not in _UNAMBIGUOUS):
            continue  # "The End", "My Side"
        if m.group("type")[0].islower() and not any(w[0].isupper() for w in m.group("name").split()):
            continue  # "down the road": a lowercase type needs a capitalised name
        streets.append((m.start(), m.end(), specific))
    street_starts = {s: i for i, (s, _, _) in enumerate(streets)}

    spans = list(streets)
    for m in _BUILDING.finditer(text):
        specific = bool(m.group("num") or m.group("unit"))
        gap = _JOIN.match(text, m.end())
        follows = street_starts.get(gap.end()) if gap else None
        if follows is not None:
            # "Ivy House, 3 High Street": one address covering both.
            _, s_end, _ = streets[follows]
            spans.append((m.start(), s_end, True))
        elif specific or m.group("kind") in _BUILDINGS_STANDALONE:
            spans.append((m.start(), m.end(), specific))

    # Drop spans contained in a longer one; keep the earliest-longest.
    spans.sort(key=lambda x: (x[0], -x[1]))
    out: List[Tuple[int, int, bool]] = []
    for s, e, spec in spans:
        if out and s < out[-1][1]:
            ps, pe, pspec = out[-1]
            out[-1] = (ps, max(pe, e), pspec or spec)
        else:
            out.append((s, e, spec))
    return out


class StreetAddressRecognizer(EntityRecognizer):
    ENTITY = "STREET_ADDRESS"

    def __init__(self, score_with_number: float = 0.8, score_street_only: float = 0.6):
        self.scores = (score_street_only, score_with_number)
        super().__init__(supported_entities=[self.ENTITY], supported_language="en",
                         name="StreetAddressRecognizer")

    def load(self) -> None:
        pass

    def analyze(self, text: str, entities: List[str], nlp_artifacts=None) -> List[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        return [
            RecognizerResult(self.ENTITY, s, e, self.scores[specific])
            for s, e, specific in find_addresses(text)
        ]


def all_recognizers() -> List[EntityRecognizer]:
    return [SpokenUkPostcodeRecognizer(), StreetAddressRecognizer()]


__all__ = [
    "SpokenUkPostcodeRecognizer", "StreetAddressRecognizer", "all_recognizers",
    "find_postcodes", "find_addresses",
]
