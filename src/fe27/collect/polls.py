"""Opinion polls from the English Wikipedia poll tracker.

The page lists every published poll with all its scenarios ("hypothèses"):
one row per scenario, the pollster/date/sample cells spanning the rows of
the same poll. Campaign events (declarations, withdrawals, debates) are
interleaved as full-width rows; we keep them as a dated event log.

Outputs (long format, one row per poll x scenario x candidate):
  data/raw/polls_first_round.csv
  data/raw/polls_second_round.csv
  data/raw/campaign_events.csv
"""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re

import pandas as pd
from bs4 import BeautifulSoup, Tag

from .. import config
from ..http import get_json

log = logging.getLogger("fe27.polls")

PAGE = "Opinion_polling_for_the_2027_French_presidential_election"
API = "https://en.wikipedia.org/w/api.php"

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}

POLLSTERS = [
    ("ifop", "Ifop"), ("harris", "Harris Interactive"), ("toluna", "Harris Interactive"),
    ("opinionway", "OpinionWay"), ("opinion way", "OpinionWay"), ("elabe", "Elabe"),
    ("ipsos", "Ipsos BVA"), ("bva", "Ipsos BVA"), ("cluster", "Cluster17"),
    ("yougov", "YouGov"), ("odoxa", "Odoxa"), ("verian", "Verian"), ("kantar", "Verian"),
    ("atlas", "AtlasIntel"), ("vivavoice", "Viavoice"), ("viavoice", "Viavoice"),
    ("bfm", "Elabe"),
]


def normalise_pollster(raw: str) -> str:
    low = raw.lower()
    for key, name in POLLSTERS:
        if key in low:
            return name
    return re.sub(r"\[.*?\]", "", raw).strip() or "Unknown"


def fetch_html(page: str = PAGE) -> str:
    data = get_json(API, params={"action": "parse", "page": page, "prop": "text",
                                 "format": "json", "formatversion": "2", "redirects": "1"})
    return data["parse"]["text"]


# --------------------------------------------------------------------------
# Table grid expansion (rowspan / colspan)
# --------------------------------------------------------------------------

def table_grid(table: Tag) -> list[list[tuple[str, str]]]:
    """Expand a HTML table into a rectangular grid of (tag, text) cells."""
    grid: list[list[tuple[str, str] | None]] = []
    pending: dict[tuple[int, int], tuple[str, str]] = {}
    for r, tr in enumerate(table.find_all("tr")):
        row: list[tuple[str, str] | None] = []
        c = 0
        cells = tr.find_all(["th", "td"], recursive=False)
        it = iter(cells)
        while True:
            while (r, c) in pending:
                row.append(pending.pop((r, c)))
                c += 1
            cell = next(it, None)
            if cell is None:
                break
            for sup in cell.find_all("sup"):
                sup.decompose()
            text = cell.get_text(" ", strip=True)
            item = (cell.name, text)
            rs = _int(cell.get("rowspan"), 1)
            cs = _int(cell.get("colspan"), 1)
            for dc in range(cs):
                row.append(item if dc == 0 else ("span", text))
                for dr in range(1, rs):
                    pending[(r + dr, c + dc)] = item
            c += cs
        # flush trailing rowspans
        while (r, c) in pending:
            row.append(pending.pop((r, c)))
            c += 1
        grid.append(row)
    width = max((len(r) for r in grid), default=0)
    return [r + [("td", "")] * (width - len(r)) for r in grid]


def _int(v, default):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# Cell parsers
# --------------------------------------------------------------------------

def parse_share(text: str) -> float | None:
    t = text.replace(",", ".").replace(" ", "").strip()
    if not t or t in {"–", "-", "—", "N/A", "n/a"}:
        return None
    if t.startswith("<"):
        return 0.5
    m = re.search(r"(\d+(?:\.\d+)?)\s*%?", t)
    return float(m.group(1)) if m else None


def parse_sample(text: str) -> int | None:
    digits = re.sub(r"[^\d]", "", text.split("(")[0])
    return int(digits) if digits else None


DATE_RE = re.compile(r"(\d{1,2})?\s*([A-Za-z]{3,9})?\.?\s*(\d{4})?")


def parse_dates(text: str) -> tuple[dt.date | None, dt.date | None]:
    """Parse '18– 19 Nov 2026', '28 Oct – 2 Nov 2026', '30 Sep–1 Oct2026'."""
    t = re.sub(r"(\d)([A-Za-z])", r"\1 \2", text)
    t = re.sub(r"([A-Za-z])(\d)", r"\1 \2", t)
    t = t.replace("–", "-").replace("—", "-")
    parts = [p.strip() for p in t.split("-") if p.strip()]
    if not parts:
        return None, None
    tokens = []
    for p in parts:
        day = month = year = None
        for w in p.split():
            if w.isdigit() and len(w) == 4:
                year = int(w)
            elif w.isdigit():
                day = int(w)
            elif w[:3].lower() in MONTHS:
                month = MONTHS[w[:3].lower()]
        tokens.append([day, month, year])
    end = tokens[-1]
    start = tokens[0]
    if end[2] is None or end[1] is None:
        return None, None
    if end[0] is None:
        end[0] = 15
    start[2] = start[2] or end[2]
    start[1] = start[1] or end[1]
    start[0] = start[0] or end[0]
    try:
        e = dt.date(end[2], end[1], end[0])
        s = dt.date(start[2], start[1], start[0])
    except ValueError:
        return None, None
    if s > e:
        s = s.replace(year=s.year - 1)
    return s, e


# --------------------------------------------------------------------------
# Page parsing
# --------------------------------------------------------------------------

def _section(table: Tag) -> tuple[str, str, str]:
    """(h2 title, h3 title, closest heading title) of a table."""
    clean = lambda h: re.sub(r"\[\s*edit\s*\]", "", h.get_text(" ", strip=True)).strip() if h else ""
    h2 = table.find_previous("h2")
    h3 = table.find_previous("h3")
    if h2 is not None and h3 is not None and h3.sourceline is not None and h2.sourceline is not None \
            and (h3.sourceline, h3.sourcepos or 0) < (h2.sourceline, h2.sourcepos or 0):
        h3 = None  # the closest h3 belongs to an earlier section
    hx = table.find_previous(["h2", "h3", "h4"])
    return clean(h2), clean(h3), clean(hx)


def _header(grid) -> tuple[int, list[str]]:
    """Number of header rows and one label per column."""
    n = 0
    for row in grid:
        if any(tag == "td" for tag, _ in row):
            break
        n += 1
    labels = []
    for j in range(len(grid[0])):
        texts = []
        for i in range(n):
            tag, txt = grid[i][j]
            if txt and txt not in texts:
                texts.append(txt)
        labels.append(" ".join(texts))
    return n, labels


def parse_page(html: str):
    soup = BeautifulSoup(html, "lxml")
    reg = config.registry()
    first, second, events = [], [], []
    scen_counter: dict[str, int] = {}
    for table in soup.select("table.wikitable"):
        h2, h3, hx = _section(table)
        h2l, hxl = h2.lower(), hx.lower()
        if any(w in t for t in (h2l, h3.lower(), hxl) for w in ("re-run", "rerun", "generic")):
            continue
        if h2l.startswith("first round") or h2l.startswith("scenario"):
            kind = "first"
        elif h2l.startswith("second round"):
            kind = "second"
        else:
            continue
        grid = table_grid(table)
        if len(grid) < 2:
            continue
        nh, labels = _header(grid)
        lab = [l.lower() for l in labels]
        try:
            i_firm = next(i for i, l in enumerate(lab) if "polling" in l or "firm" in l)
            i_date = next(i for i, l in enumerate(lab) if "date" in l or "fieldwork" in l)
        except StopIteration:
            continue
        i_n = next((i for i, l in enumerate(lab) if "sample" in l), None)
        cand_cols = {}
        for j, l in enumerate(labels):
            if j in (i_firm, i_date, i_n):
                continue
            name = reg.resolve(l)
            if name:
                cand_cols[j] = name
        if kind == "second" and len(cand_cols) < 2:
            # names only in the section title: "Mélenchon vs. Le Pen"
            names = [reg.resolve(x) for x in re.split(r"\s+vs\.?\s+", hx)]
            vcols = [j for j in range(len(labels)) if j not in (i_firm, i_date, i_n)
                     and "abst" not in lab[j]]
            if len(names) == 2 and all(names) and len(vcols) >= 2:
                cand_cols = {vcols[0]: names[0], vcols[1]: names[1]}
        if not cand_cols:
            continue
        for row in grid[nh:]:
            firm_txt = row[i_firm][1]
            date_txt = row[i_date][1]
            values = {name: parse_share(row[j][1]) for j, name in cand_cols.items()}
            n_vals = sum(v is not None for v in values.values())
            # Event rows: one wide cell spanning the candidate columns.
            spans = [row[j][0] == "span" for j in cand_cols]
            if (not firm_txt or row[i_firm][0] == "span") and (n_vals == 0 or (spans and sum(spans) > len(spans) / 2)):
                text = next((row[j][1] for j in cand_cols if row[j][1]), "")
                s, e = parse_dates(date_txt)
                if text and e:
                    events.append({"date": e, "text": text, "section": hx})
                continue
            if n_vals < 2:
                continue
            s, e = parse_dates(date_txt)
            if e is None:
                continue
            pollster = normalise_pollster(firm_txt)
            if re.search(r"election|result|élection", pollster, re.I):
                continue  # actual results rows (e.g. "2022 election")
            sample = parse_sample(row[i_n][1]) if i_n is not None else None
            poll_key = f"{pollster}|{e}|{sample}"
            poll_id = hashlib.md5(poll_key.encode()).hexdigest()[:10]
            k = scen_counter.get(poll_id, 0)
            scen_counter[poll_id] = k + 1
            base = {"poll_id": poll_id, "pollster": pollster, "start_date": s, "end_date": e,
                    "sample_size": sample, "section": hx}
            if kind == "first":
                for name, v in values.items():
                    if v is not None:
                        first.append({**base, "scenario": k, "candidate": name, "share": v})
            else:
                pair = [(name, v) for name, v in values.items() if v is not None]
                if len(pair) != 2:
                    continue
                (a, va), (b, vb) = pair
                if va + vb <= 0:
                    continue
                second.append({**base, "candidate_a": a, "candidate_b": b,
                               "share_a": 100 * va / (va + vb), "share_b": 100 * vb / (va + vb)})
    fr = pd.DataFrame(first)
    sr = pd.DataFrame(second)
    ev = pd.DataFrame(events)
    return clean_first_round(fr), clean_second_round(sr), clean_events(ev)


def merge_surnames(names: list[str]) -> dict[str, str]:
    """Map surname-only labels ("Darmanin") to the full name seen elsewhere."""
    out = {}
    for n in names:
        if len(n.split()) == 1 or n.split()[0].lower() in {"de", "le"}:
            full = [m for m in names if m != n and m.endswith(" " + n)]
            if len(full) == 1:
                out[n] = full[0]
    return out


def clean_first_round(fr: pd.DataFrame) -> pd.DataFrame:
    if fr.empty:
        return fr
    fr["candidate"] = fr["candidate"].replace(merge_surnames(sorted(fr.candidate.unique())))
    # A scenario is identified by its values: the same poll can be listed in
    # the main table and again in the "scenario polling" section.
    fr = fr.sort_values(["poll_id", "scenario", "candidate"])
    sig = (fr.groupby(["poll_id", "scenario"])
             .apply(lambda g: "|".join(f"{c}:{v:g}" for c, v in zip(g.candidate, g.share)), include_groups=False)
             .rename("sig").reset_index())
    sig = sig.drop_duplicates(["poll_id", "sig"])
    fr = fr.merge(sig[["poll_id", "scenario"]], on=["poll_id", "scenario"])
    # Re-index scenarios 0..k-1 per poll and drop implausible totals.
    fr["scenario"] = fr.groupby("poll_id")["scenario"].rank(method="dense").astype(int) - 1
    tot = fr.groupby(["poll_id", "scenario"])["share"].transform("sum")
    fr = fr[(tot > 85) & (tot < 115)].copy()
    fr["scenario_id"] = fr["poll_id"] + "-" + fr["scenario"].astype(str)
    return fr.reset_index(drop=True)


def clean_second_round(sr: pd.DataFrame) -> pd.DataFrame:
    if sr.empty:
        return sr
    m = merge_surnames(sorted(set(sr.candidate_a) | set(sr.candidate_b)))
    sr["candidate_a"] = sr["candidate_a"].replace(m)
    sr["candidate_b"] = sr["candidate_b"].replace(m)
    return sr.drop_duplicates(["pollster", "end_date", "candidate_a", "candidate_b", "share_a"]).reset_index(drop=True)


def clean_events(ev: pd.DataFrame) -> pd.DataFrame:
    if ev.empty:
        return ev
    return ev.drop_duplicates(["date", "text"]).sort_values("date", ascending=False).reset_index(drop=True)


def collect(html: str | None = None) -> dict[str, pd.DataFrame]:
    html = html or fetch_html()
    fr, sr, ev = parse_page(html)
    if fr.empty:
        raise RuntimeError("No first-round polls parsed: the Wikipedia layout may have changed")
    out = {"polls_first_round": fr, "polls_second_round": sr, "campaign_events": ev}
    for name, df in out.items():
        df.to_csv(config.RAW / f"{name}.csv", index=False)
    log.info("polls: %d first-round rows (%d polls), %d runoff rows, %d events",
             len(fr), fr.poll_id.nunique(), len(sr), len(ev))
    return out


def load() -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("polls_first_round", "polls_second_round", "campaign_events"):
        path = config.RAW / f"{name}.csv"
        df = pd.read_csv(path) if path.exists() else pd.DataFrame()
        for col in ("start_date", "end_date", "date"):
            if col in df:
                df[col] = pd.to_datetime(df[col]).dt.date
        out[name] = df
    return out
