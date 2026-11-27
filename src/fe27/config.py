"""Project configuration: paths, election dates, candidate registry."""
from __future__ import annotations

import datetime as dt
import os
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
FORECASTS = DATA / "forecasts"
SITE_SRC = ROOT / "site"
SITE_OUT = ROOT / "_site"

for _p in (RAW, PROCESSED, FORECASTS):
    _p.mkdir(parents=True, exist_ok=True)

BLOCS = ["far_left", "left_radical", "left", "centre", "right", "far_right", "other"]
BLOC_LABELS = {
    "far_left": "Extrême gauche",
    "left_radical": "Gauche radicale",
    "left": "Gauche sociale-démocrate et écologiste",
    "centre": "Centre",
    "right": "Droite",
    "far_right": "Extrême droite",
    "other": "Autres",
}

USER_AGENT = (
    "French-elections-2027/1.0 (student research project; "
    "https://github.com/Charleslez114/French-elections-2027)"
)


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def fold(text: str) -> str:
    """Lower-case, accent-free, single-spaced version of a name."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z\- ]", " ", text)).strip().lower()


@dataclass
class Candidate:
    name: str
    party: str = "DIV"
    bloc: str = "other"
    color: str = "#8C8C8C"
    wiki_fr: str | None = None
    run_prior: float = 0.3
    group: str | None = None
    aliases: list[str] = field(default_factory=list)
    youtube: str | None = None
    bluesky: str | None = None
    known: bool = True

    @property
    def id(self) -> str:
        return slugify(self.name)

    @property
    def surname(self) -> str:
        parts = self.name.split()
        if len(parts) >= 3 and parts[-2].lower() in {"de", "le", "du"}:
            return " ".join(parts[-2:])
        if parts[-2:-1] and parts[-2] in {"Le", "De"}:
            return " ".join(parts[-2:])
        return parts[-1]


@lru_cache(maxsize=1)
def _load() -> dict:
    with open(CONFIG_DIR / "candidates.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def election_dates() -> dict[str, dt.date]:
    e = _load()["election"]
    return {k: (v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v))) for k, v in e.items()}


FIRST_ROUND = election_dates()["first_round"]
SECOND_ROUND = election_dates()["second_round"]


@lru_cache(maxsize=1)
def candidates() -> list[Candidate]:
    return [Candidate(**c) for c in _load()["candidates"]]


class Registry:
    """Resolves the many spellings of a candidate name to one canonical name."""

    def __init__(self) -> None:
        self.by_name = {c.name: c for c in candidates()}
        self._index: dict[str, str] = {}
        surnames: dict[str, list[str]] = {}
        for c in candidates():
            for alias in [c.name, *c.aliases]:
                self._index[fold(alias)] = c.name
            surnames.setdefault(fold(c.surname), []).append(c.name)
        # A surname resolves only if it is unique among tracked candidates.
        for s, names in surnames.items():
            if len(names) == 1:
                self._index.setdefault(s, names[0])
        self.extra: dict[str, Candidate] = {}

    def resolve(self, raw: str) -> str | None:
        """Canonical name for a raw label, or None if it is not a person."""
        label = re.sub(r"\[.*?\]", "", raw)
        label = re.sub(r"\(.*?\)", "", label).strip()
        if not label:
            return None
        key = fold(label)
        if key in self._index:
            return self._index[key]
        # "Mélenchon LFI" / "Le Pen RN": drop a trailing party acronym.
        words = label.split()
        while len(words) > 1 and (words[-1].isupper() or words[-1] in {"LÉ", "R!", "D!"}):
            words = words[:-1]
            key = fold(" ".join(words))
            if key in self._index:
                return self._index[key]
        # "Christine de Lagarde" vs "Christine Lagarde": same first and last word
        toks = fold(" ".join(words)).split()
        if len(toks) >= 2:
            for c in candidates():
                ct = fold(c.name).split()
                if ct[0] == toks[0] and ct[-1] == toks[-1]:
                    self._index[fold(" ".join(words))] = c.name
                    return c.name
        lowered = key
        if any(t in lowered for t in ("generic", "abs", "other", "autre", "blank", "undecided", "none")):
            return None
        if len(lowered) < 3:
            return None
        # Unknown person: register on the fly so new entrants are modelled.
        name = " ".join(words)
        self._index[fold(name)] = name
        self.extra.setdefault(name, Candidate(name=name, known=False))
        return name

    def get(self, name: str) -> Candidate:
        if name in self.by_name:
            return self.by_name[name]
        return self.extra.setdefault(name, Candidate(name=name, known=False))


@lru_cache(maxsize=1)
def registry() -> Registry:
    return Registry()


def env(name: str) -> str | None:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else None
