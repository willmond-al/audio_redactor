"""Address and postcode recognizers on transcript-style text (no ML models needed)."""

import pytest

from app.recognizers import find_addresses, find_postcodes


def _postcodes(text):
    return [text[s:e] for s, e, _ in find_postcodes(text)]


def _addresses(text):
    return [text[s:e] for s, e, _ in find_addresses(text)]


@pytest.mark.parametrize("text, expected", [
    ("my postcode is SW1A 1AA thanks", "SW1A 1AA"),
    ("it's sw1a1aa", "sw1a1aa"),
    ("that's E1 6AN.", "E1 6AN"),
    ("M1 1AE", "M1 1AE"),
    ("send it to B33 8TH please", "B33 8TH"),
    ("it's S W 1 A, 1 A A", "S W 1 A, 1 A A"),
    ("postcode M one one double A", "M one one double A"),
    ("CR2 6XH", "CR2 6XH"),
    ("DN55 1PT", "DN55 1PT"),
    ("that's L oh six two B X", "L oh six two B X"),  # spoken zero
])
def test_postcodes_found(text, expected):
    assert _postcodes(text) == [expected]


@pytest.mark.parametrize("text, expected", [
    ("Rosebery Avenue, EC1R40N Send the forms", "EC1R40N"),  # "4TN" heard as "40N"
    ("E-C-1-R-40-N send", "E-C-1-R-40-N"),
])
def test_misheard_postcodes_found_as_loose(text, expected):
    [(s, e, exact)] = find_postcodes(text)
    assert text[s:e] == expected and not exact


@pytest.mark.parametrize("text", [
    "I have 2 dogs and a cat",
    "the A1 2000 was late",  # second half must contain a letter
    "we met at 10 am on the 1st",
    "see me at 10 so we can go",
    "call me back on 0207 946 0000",
    "it was A1 quality",
    "I'm in SW1 most days",  # outward code alone isn't a full postcode
])
def test_postcodes_not_found(text):
    assert _postcodes(text) == []


@pytest.mark.parametrize("text, expected", [
    ("I live at 22 Baker Street in London", "22 Baker Street"),
    ("it's Flat 4, 17 Rosebery Avenue", "Flat 4, 17 Rosebery Avenue"),
    ("we're at 12a Church Lane now", "12a Church Lane"),
    ("forty two Wallaby Way", "forty two Wallaby Way"),
    ("number one hundred and five Old Kent Road", "one hundred and five Old Kent Road"),
    ("she's on Station Road.", "Station Road"),
    ("it's 3 St Mary's Close", "3 St Mary's Close"),
])
def test_addresses_found(text, expected):
    assert _addresses(text) == [expected]


@pytest.mark.parametrize("text", [
    "I have 3 kids in the park",
    "no way",
    "let's walk down the road",
    "close the door",
])
def test_addresses_not_found(text):
    assert _addresses(text) == []


@pytest.mark.parametrize("text, expected", [
    ("I live at 5 Wilton Mews", "5 Wilton Mews"),
    ("it's The Mews, Hampstead", "The Mews"),
    ("she's in Holland Park Mews now", "Holland Park Mews"),
    ("22-24 Baker Street", "22-24 Baker Street"),
    ("12 The Paddocks", "12 The Paddocks"),
    ("2 Bridle Path", "2 Bridle Path"),
    ("33 Elm Croft", "33 Elm Croft"),
    ("6 Mill Wynd", "6 Mill Wynd"),
    ("4 The Ridge", "4 The Ridge"),
    ("4 Abbey road", "4 Abbey road"),  # lowercase street type from Whisper
    ("Rose Cottage, Station Road", "Rose Cottage, Station Road"),
    ("The Old Rectory, Church Lane", "The Old Rectory, Church Lane"),
    ("Ivy House, 3 High Street", "Ivy House, 3 High Street"),
    ("Flat 3, Kensington Mansions", "Flat 3, Kensington Mansions"),
    ("Apple Tree Farm", "Apple Tree Farm"),
    # How Whisper actually wrote these in a test recording:
    ("My address is 5 Wilton Muse.", "5 Wilton Muse"),
    ("We also own 12 the Paddocks and", "12 the Paddocks"),
])
def test_more_address_forms(text, expected):
    assert _addresses(text) == [expected]


@pytest.mark.parametrize("text", [
    "we went to the Opera House",  # building words that need a number or street
    "the White House said",
    "Town Hall meeting",
    "she works at Parliament House, Westminster",
    "My Side", "The End", "That Way", "No Way Out", "The Ridge",  # ordinary phrases
    "This Bank Holiday",
    "Sunday drive",
    "I sat in the Park",
    "that was the end",
    "My Muse",
])
def test_more_non_addresses(text):
    assert _addresses(text) == []


def test_address_does_not_join_lines():
    assert _addresses("Kind regards\nHigh Street") == ["High Street"]


def test_has_house_number_flag():
    assert [n for *_, n in find_addresses("22 Baker Street and Station Road")] == [True, False]
