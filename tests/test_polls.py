import datetime as dt
from pathlib import Path

import pytest

from fe27 import config
from fe27.collect import polls

FIXTURE = Path(__file__).parent / "fixtures" / "wikipedia_polls_2027.html"


@pytest.fixture(scope="module")
def parsed():
    return polls.parse_page(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("text,start,end", [
    ("18– 19 Nov 2026", dt.date(2026, 11, 18), dt.date(2026, 11, 19)),
    ("25–26 Nov2026", dt.date(2026, 11, 25), dt.date(2026, 11, 26)),
    ("28 Oct – 2 Nov 2026", dt.date(2026, 10, 28), dt.date(2026, 11, 2)),
    ("30 Dec 2026 – 3 Jan 2027", dt.date(2026, 12, 30), dt.date(2027, 1, 3)),
    ("21 Nov 2026", dt.date(2026, 11, 21), dt.date(2026, 11, 21)),
])
def test_parse_dates(text, start, end):
    assert polls.parse_dates(text) == (start, end)


@pytest.mark.parametrize("raw,name", [
    ("Mélenchon LFI", "Jean-Luc Mélenchon"),
    ("Le Pen RN", "Marine Le Pen"),
    ("Philippe HOR", "Édouard Philippe"),
    ("Arthaud (LO)", "Nathalie Arthaud"),
    ("Dominique de Villepin", "Dominique de Villepin"),
    ("Eric Zemmour", "Éric Zemmour"),
    ("Christine de Lagarde", "Christine Lagarde"),
])
def test_registry_resolves(raw, name):
    assert config.registry().resolve(raw) == name


@pytest.mark.parametrize("raw", ["Abs.", "Generic RN", "Others", ""])
def test_registry_ignores_non_candidates(raw):
    assert config.registry().resolve(raw) is None


def test_shares(parsed):
    assert polls.parse_share("33%") == 33.0
    assert polls.parse_share("<1%") == 0.5
    assert polls.parse_share("19.5%") == 19.5
    assert polls.parse_share("–") is None


def test_first_round_table(parsed):
    fr, sr, ev = parsed
    assert fr.poll_id.nunique() > 50
    # every scenario adds up to roughly 100 %
    tot = fr.groupby("scenario_id").share.sum()
    assert tot.between(85, 115).all()
    nov = fr[fr.end_date >= dt.date(2026, 11, 1)]
    assert {"Marine Le Pen", "Jean-Luc Mélenchon", "David Lisnard"} <= set(nov.candidate)
    # pollster normalisation and no results rows
    assert not fr.pollster.str.contains("election", case=False).any()
    assert "Harris Interactive" in set(fr.pollster)


def test_scenarios_kept_per_poll(parsed):
    fr, _, _ = parsed
    ifop = fr[(fr.pollster == "Ifop") & (fr.end_date == dt.date(2026, 11, 16))]
    assert ifop.scenario_id.nunique() >= 5


def test_second_round_and_events(parsed):
    _, sr, ev = parsed
    pairs = set(zip(sr.candidate_a, sr.candidate_b))
    assert ("Jean-Luc Mélenchon", "Marine Le Pen") in pairs
    assert ((sr.share_a + sr.share_b - 100).abs() < 1e-6).all()
    assert ev.text.str.contains("Riner").any()
