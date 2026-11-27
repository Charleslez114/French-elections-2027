"""Prediction markets: Polymarket, Kalshi (real money) and Manifold (play money).

All three expose free public read APIs, no key needed.

Outputs
  data/raw/markets_snapshot.csv   one row per (date, source, market, candidate)
  data/raw/markets_history.csv    daily price history (Polymarket winner market)
"""
from __future__ import annotations

import datetime as dt
import json
import logging

import pandas as pd

from .. import config
from ..http import Breaker, get_json

log = logging.getLogger("fe27.markets")

GAMMA = "https://gamma-api.polymarket.com/events"
CLOB_HISTORY = "https://clob.polymarket.com/prices-history"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2/events/{ticker}"
MANIFOLD = "https://api.manifold.markets/v0/slug/{slug}"

POLYMARKET_EVENTS = {
    "winner": "next-french-presidential-election",
    "qualify": "next-french-presidential-election-who-will-advance-to-the-2nd-round",
    "ballot": "2027-french-presidential-election-who-will-be-on-the-ballot",
    "first_place": "french-presidential-election-first-round-winner",
}
KALSHI_EVENTS = {"winner": "KXFRENCHPRES-27"}
MANIFOLD_MARKETS = {
    "winner": "who-will-win-the-2027-french-presid",
    "qualify": "who-will-make-the-second-round-of-t",
}


def _mid(bid, ask, last) -> float | None:
    try:
        bid = float(bid) if bid not in (None, "") else None
        ask = float(ask) if ask not in (None, "") else None
        last = float(last) if last not in (None, "") else None
    except (TypeError, ValueError):
        return None
    if bid is not None and ask is not None and ask >= bid and ask - bid <= 0.10:
        return (bid + ask) / 2
    return last if last is not None else (ask if ask is not None else bid)


def polymarket_event(slug: str) -> list[dict]:
    data = get_json(GAMMA, params={"slug": slug}, throttle_key="poly", min_interval=0.5)
    if not data:
        return []
    ev = data[0]
    rows = []
    for m in ev.get("markets", []):
        if m.get("closed") or not m.get("active", True):
            continue
        name = (m.get("groupItemTitle") or "").strip()
        if not name or name.lower() in {"other", "another candidate"}:
            continue
        try:
            prices = json.loads(m.get("outcomePrices") or "[]")
            yes = float(prices[0]) if prices else None
        except (ValueError, TypeError):
            yes = None
        p = _mid(m.get("bestBid"), m.get("bestAsk"), m.get("lastTradePrice")) or yes
        token = None
        try:
            token = json.loads(m.get("clobTokenIds") or "[]")[0]
        except (ValueError, IndexError, TypeError):
            pass
        rows.append({"candidate_raw": name, "prob": p, "volume": float(m.get("volume") or 0),
                     "token": token})
    return rows


def kalshi_event(ticker: str) -> list[dict]:
    data = get_json(KALSHI.format(ticker=ticker), params={"with_nested_markets": "true"},
                    throttle_key="kalshi", min_interval=0.5)
    rows = []
    for m in data.get("event", data).get("markets", []):
        if m.get("status") not in (None, "active", "open"):
            continue
        name = m.get("yes_sub_title") or (m.get("custom_strike") or {}).get("Person")
        p = _mid(m.get("yes_bid_dollars"), m.get("yes_ask_dollars"), m.get("last_price_dollars"))
        if name and p is not None:
            rows.append({"candidate_raw": name, "prob": p, "volume": float(m.get("volume_fp") or 0)})
    return rows


def manifold_market(slug: str) -> list[dict]:
    data = get_json(MANIFOLD.format(slug=slug), throttle_key="manifold", min_interval=0.3)
    rows = []
    for a in data.get("answers", []):
        name = a.get("text", "").strip()
        if not name or name.lower().startswith("other"):
            continue
        rows.append({"candidate_raw": name, "prob": float(a.get("probability", 0)),
                     "volume": float(a.get("volume", 0) or 0)})
    return rows


def _resolve(rows: list[dict]) -> list[dict]:
    reg = config.registry()
    out = []
    for r in rows:
        name = reg.resolve(r["candidate_raw"])
        if name:
            out.append({**r, "candidate": name})
    return out


def collect(today: dt.date | None = None) -> pd.DataFrame:
    today = today or dt.date.today()
    frames = []
    jobs = [("polymarket", k, lambda s=s: polymarket_event(s)) for k, s in POLYMARKET_EVENTS.items()]
    jobs += [("kalshi", k, lambda t=t: kalshi_event(t)) for k, t in KALSHI_EVENTS.items()]
    jobs += [("manifold", k, lambda s=s: manifold_market(s)) for k, s in MANIFOLD_MARKETS.items()]
    tokens = {}
    for source, market, fn in jobs:
        try:
            rows = _resolve(fn())
        except Exception as exc:  # one failing source must not stop the pipeline
            log.warning("markets: %s/%s failed: %s", source, market, exc)
            continue
        for r in rows:
            frames.append({"date": today, "source": source, "market": market, "candidate": r["candidate"],
                           "prob": r["prob"], "volume": r["volume"]})
            if source == "polymarket" and market == "winner" and r.get("token") and (r["prob"] or 0) >= 0.005:
                tokens[r["candidate"]] = r["token"]
        log.info("markets: %s/%s -> %d contracts", source, market, len(rows))
    snap = pd.DataFrame(frames)
    path = config.RAW / "markets_snapshot.csv"
    if path.exists() and not snap.empty:
        old = pd.read_csv(path, parse_dates=["date"])
        old["date"] = old.date.dt.date
        old = old[old.date != today]
        snap = pd.concat([old, snap], ignore_index=True)
    if not snap.empty:
        snap.to_csv(path, index=False)
    _history(tokens)
    return snap


def _history(tokens: dict[str, str]) -> None:
    """Daily price history of the main Polymarket contracts (backfill)."""
    rows = []
    br = Breaker("polymarket history", budget=180)
    for cand, tok in tokens.items():
        if br.open:
            break
        try:
            h = get_json(CLOB_HISTORY, params={"market": tok, "interval": "max", "fidelity": 1440},
                         throttle_key="clob", min_interval=0.3, patient=False, timeout=30)
            br.ok()
        except Exception as exc:
            br.fail(exc)
            continue
        for pt in h.get("history", []):
            rows.append({"date": dt.datetime.utcfromtimestamp(pt["t"]).date(), "candidate": cand,
                         "prob": float(pt["p"])})
    if rows:
        hist = pd.DataFrame(rows).groupby(["date", "candidate"], as_index=False).prob.last()
        hist.to_csv(config.RAW / "markets_history.csv", index=False)


def load_snapshot() -> pd.DataFrame:
    path = config.RAW / "markets_snapshot.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "source", "market", "candidate", "prob", "volume"])
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df.date).dt.date
    return df


SOURCE_WEIGHT = {"polymarket": 0.6, "kalshi": 0.3, "manifold": 0.1}
TARGET = {"winner": 1.0, "qualify": 2.0, "first_place": 1.0}


def power_normalise(probs: dict[str, float], target: float) -> dict[str, float]:
    """Remove the overround with the power method: p_i^k, sum = target.

    Unlike proportional scaling, this shrinks long shots more than
    favourites, which corrects part of the favourite-longshot bias of
    prediction markets (Clarke et al. 2017)."""
    p = {c: min(max(v, 1e-6), 0.999) for c, v in probs.items() if v is not None}
    if not p or sum(p.values()) <= target:
        return p
    lo, hi = 1.0, 20.0
    for _ in range(60):
        k = (lo + hi) / 2
        s = sum(v ** k for v in p.values())
        lo, hi = (k, hi) if s > target else (lo, k)
    return {c: v ** k for c, v in p.items()}


def consensus(snap: pd.DataFrame, market: str, asof: dt.date | None = None,
              normalise: bool = True) -> dict[str, float]:
    """Weighted average across sources of the latest snapshot, overround removed."""
    if snap.empty:
        return {}
    d = snap[snap.market == market]
    if asof:
        d = d[d.date <= asof]
    if d.empty:
        return {}
    d = d[d.date == d.date.max()]
    out: dict[str, float] = {}
    wsum: dict[str, float] = {}
    for src, g in d.groupby("source"):
        probs = g.groupby("candidate").prob.mean().to_dict()
        if normalise and market in TARGET:
            probs = power_normalise(probs, TARGET[market])
        w = SOURCE_WEIGHT.get(src, 0.1)
        for c, p in probs.items():
            out[c] = out.get(c, 0.0) + w * p
            wsum[c] = wsum.get(c, 0.0) + w
    res = {c: out[c] / wsum[c] for c in out}
    if normalise and market == "winner":
        s = sum(res.values())
        res = {c: v / s for c, v in res.items()}
    return res
