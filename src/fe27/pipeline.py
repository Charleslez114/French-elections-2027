"""End-to-end daily pipeline: collect -> model -> export."""
from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from . import config, ledger
from .collect import altdata as altcol
from .collect import markets as mk
from .collect import polls as pollmod
from .model import altdata as altmod
from .model import ensemble
from .model import firstround as frm
from .model import runoff as rom
from .model import simulate as sim

log = logging.getLogger("fe27")

HISTORY = config.FORECASTS / "history.csv"
NOWCAST = config.PROCESSED / "nowcast_realtime.csv"
BACKFILL_START = dt.date(2026, 7, 8)   # Le Pen's candidacy after the appeal ruling


def in_blackout(now: dt.datetime | None = None) -> bool:
    """Loi n° 77-808, art. 11: no publication of polls - and of vote simulations
    based on polls, which the law treats as polls (art. 1) - on the eve and
    the day of each round, until the last polling stations close (20:00)."""
    from zoneinfo import ZoneInfo
    paris = ZoneInfo("Europe/Paris")
    now = (now or dt.datetime.now(tz=paris)).astimezone(paris)
    for vote in (config.FIRST_ROUND, config.SECOND_ROUND):
        start = dt.datetime.combine(vote - dt.timedelta(days=1), dt.time(0, 0), tzinfo=paris)
        end = dt.datetime.combine(vote, dt.time(20, 0), tzinfo=paris)
        if start <= now < end:
            return True
    return False


def today() -> dt.date:
    override = config.env("FE27_TODAY")
    return dt.date.fromisoformat(override) if override else dt.datetime.utcnow().date()


# ------------------------------------------------------------------ collect

def collect() -> dict:
    status = {}
    p = pollmod.collect()
    status["polls"] = {"first_round_rows": len(p["polls_first_round"]),
                       "polls": int(p["polls_first_round"].poll_id.nunique()),
                       "runoff_rows": len(p["polls_second_round"])}
    for name, fn in (("markets", lambda: mk.collect(today())),
                     ("altdata", lambda: altcol.collect(p["polls_first_round"], today())),
                     ("economy", altcol.economy)):
        try:
            out = fn()
            status[name] = {"rows": int(len(out))}
        except Exception as exc:  # keep going with yesterday's data
            log.exception("%s collection failed", name)
            status[name] = {"error": str(exc)[:200]}
    (config.PROCESSED / "collect_status.json").write_text(json.dumps(status, indent=2))
    return status


# ------------------------------------------------------------------ model

def realtime_nowcast(fr: pd.DataFrame, end: dt.date, start: dt.date = BACKFILL_START,
                     recompute_days: int = 30) -> pd.DataFrame:
    """Poll average as it was known on each date (no hindsight)."""
    old = pd.read_csv(NOWCAST, parse_dates=["date"]) if NOWCAST.exists() else pd.DataFrame()
    if not old.empty:
        old["date"] = old.date.dt.date
        keep_before = end - dt.timedelta(days=recompute_days)
        old = old[old.date < keep_before]
        start = max(start, keep_before)
    rows = []
    d = start
    while d <= end:
        try:
            f = frm.fit(fr, d)
            for c, v in f.level.items():
                if (d - f.last_seen[c]).days <= 45:
                    rows.append({"date": d, "candidate": c, "share": v, "se": f.level_se[c]})
        except ValueError:
            pass
        d += dt.timedelta(days=1)
    new = pd.DataFrame(rows)
    out = pd.concat([old, new], ignore_index=True) if not old.empty else new
    out.to_csv(NOWCAST, index=False)
    return out


def _market_for_date(snap: pd.DataFrame, hist: pd.DataFrame, d: dt.date, market: str) -> dict[str, float]:
    live = mk.consensus(snap, market, asof=d)
    if live and snap[(snap.market == market) & (snap.date <= d)].date.max() == d:
        return live
    if market == "winner" and not hist.empty:
        # last price of each contract within the 5 previous days: the daily
        # history has holes, and one missing contract must not distort the rest
        h = hist[(hist.date <= d) & (hist.date >= d - dt.timedelta(days=5))]
        if not h.empty:
            h = h.sort_values("date").groupby("candidate").prob.last()
            if h.sum() > 0:
                return (h / h.sum()).to_dict()
    return live


def forecast_rows(res: sim.SimResult, mkt_win: dict, mkt_q: dict, kind: str) -> list[dict]:
    ens_win = ensemble.pool(res.p_win, mkt_win)
    ens_q = ensemble.pool(res.p_qualify, mkt_q, total=2.0) if mkt_q else res.p_qualify
    rows = []
    q = res.share_q.set_index("candidate") if not res.share_q.empty else pd.DataFrame()
    for c in res.candidates:
        rows.append({
            "date": res.asof, "kind": kind, "candidate": c,
            "p_run": res.p_run.get(c), "p_win": res.p_win.get(c), "p_qualify": res.p_qualify.get(c),
            "p_first": res.p_first.get(c), "p_win_market": mkt_win.get(c), "p_qualify_market": mkt_q.get(c),
            "p_win_ensemble": ens_win.get(c), "p_qualify_ensemble": min(ens_q.get(c, np.nan), 0.999),
            "share_q10": q.q10.get(c) if not q.empty else None, "share_q50": q.q50.get(c) if not q.empty else None,
            "share_q90": q.q90.get(c) if not q.empty else None,
        })
    return rows


def model(n_sims: int = 20000, backfill: bool = True) -> dict:
    t = today()
    p = pollmod.load()
    fr, sr = p["polls_first_round"], p["polls_second_round"]
    asof = min(t, fr.end_date.max() + dt.timedelta(days=60))
    snap = mk.load_snapshot()
    mhist = pd.read_csv(config.RAW / "markets_history.csv", parse_dates=["date"]) \
        if (config.RAW / "markets_history.csv").exists() else pd.DataFrame(columns=["date", "candidate", "prob"])
    if not mhist.empty:
        mhist["date"] = mhist.date.dt.date
        # trailing 5-day median per contract: removes one-day spikes such as the
        # 50 % opening price of a newly listed contract, without using future prices
        mhist = mhist.sort_values(["candidate", "date"])
        mhist["prob"] = (mhist.groupby("candidate").prob
                         .transform(lambda x: x.rolling(5, min_periods=3).median()))
        mhist = mhist.dropna(subset=["prob"])
    ballot = mk.consensus(snap, "ballot", normalise=False)

    # real-time nowcast history and alt-data layer
    nowcast = realtime_nowcast(fr, asof)
    alt = altcol.load()
    feat = altmod.features(alt)
    alt_res = altmod.fit(feat, nowcast, asof)

    # today's forecast
    f1 = frm.fit(fr, asof)
    f2 = rom.fit(sr, asof)
    res = sim.run(f1, f2, ballot, alt_res.adjustments, sim.SimParams(n=n_sims))
    mkt_win = mk.consensus(snap, "winner")
    mkt_q = mk.consensus(snap, "qualify")
    rows = forecast_rows(res, mkt_win, mkt_q, "live")
    if asof == t:  # only a genuine run of the day goes into the journal
        ledger.append(ledger.rows_from_history(rows))

    hist = pd.read_csv(HISTORY, parse_dates=["date"]) if HISTORY.exists() else pd.DataFrame()
    if not hist.empty:
        hist["date"] = hist.date.dt.date
        hist = hist[hist.date != asof]
    if backfill:
        have = set(hist.date) if not hist.empty else set()
        d = BACKFILL_START
        bf_rows = []
        while d < asof:
            if d not in have:
                try:
                    r = sim.run(frm.fit(fr, d), rom.fit(sr, d), ballot, None, sim.SimParams(n=4000))
                    bf_rows += forecast_rows(r, _market_for_date(snap, mhist, d, "winner"),
                                             _market_for_date(snap, mhist, d, "qualify"), "backfill")
                except ValueError:
                    pass
            d += dt.timedelta(days=1)
        if bf_rows:
            log.info("backfilled %d forecast days", len({r['date'] for r in bf_rows}))
            hist = pd.concat([hist, pd.DataFrame(bf_rows)], ignore_index=True)
    hist = pd.concat([hist, pd.DataFrame(rows)], ignore_index=True).sort_values(["date", "candidate"])
    hist.to_csv(HISTORY, index=False)

    state = {"asof": asof, "fr": f1, "ro": f2, "sim": res, "alt": alt_res, "markets": {
        "winner": mkt_win, "qualify": mkt_q, "ballot": ballot}, "history": hist, "nowcast": nowcast,
        "polls": p, "snapshot": snap, "altraw": alt}
    from . import export, scoring
    scoring.write()
    export.write(state)
    return state
