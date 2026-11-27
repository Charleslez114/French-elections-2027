"""Export everything the dashboard needs into _site/data/*.json."""
from __future__ import annotations

import datetime as dt
import json
import math
import shutil

import numpy as np
import pandas as pd

from . import config
from .model import ensemble
from .model import runoff as rom


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (dt.date, dt.datetime, pd.Timestamp)):
        return o.isoformat()[:10]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _records(df: pd.DataFrame) -> list[dict]:
    return _clean(df.to_dict(orient="records")) if df is not None and not df.empty else []


def write(state: dict) -> dict:
    reg = config.registry()
    res, f1, f2, alt = state["sim"], state["fr"], state["ro"], state["alt"]
    mw, mq = state["markets"]["winner"], state["markets"]["qualify"]
    ens_w = ensemble.pool(res.p_win, mw)
    ens_q = ensemble.pool(res.p_qualify, mq, total=2.0) if mq else res.p_qualify
    q = res.share_q.set_index("candidate")

    names = set(res.candidates) | {c for c, v in mw.items() if v >= 0.01}
    cand_rows = []
    for c in names:
        info = reg.get(c)
        cand_rows.append({
            "name": c, "id": info.id, "party": info.party, "bloc": info.bloc,
            "bloc_label": config.BLOC_LABELS.get(info.bloc, info.bloc), "color": info.color,
            "modelled": c in res.candidates,
            "p_run": res.p_run.get(c, state["markets"]["ballot"].get(c)),
            "p_run_source": "marché" if c in state["markets"]["ballot"] else "a priori",
            "p_win_model": res.p_win.get(c), "p_win_market": mw.get(c), "p_win": ens_w.get(c),
            "p_qualify_model": res.p_qualify.get(c), "p_qualify_market": mq.get(c),
            "p_qualify": min(ens_q.get(c, float("nan")), 0.999) if c in ens_q else None,
            "p_first": res.p_first.get(c), "p_win_if_qualified": res.p_win_if_qualified.get(c),
            "poll_level": f1.level.get(c), "poll_se": f1.level_se.get(c),
            "expected_share": res.expected_field.get(c),
            "share": ({k: q.loc[c, k] for k in ("q05", "q10", "q25", "q50", "q75", "q90", "q95", "now")}
                      if c in q.index else None),
            "alt_adj": alt.adjustments.get(c, (None, None))[0],
            "last_poll": f1.last_seen.get(c), "n_poll_obs": f1.n_obs.get(c),
            "strength": rom.strength_of(f2, c)[0] if c in res.candidates else None,
        })
    cand_rows.sort(key=lambda r: -(r["p_win"] or 0))
    main = [r["name"] for r in cand_rows if r["modelled"] and (
        (r["p_win"] or 0) >= 0.003 or (r["share"] and r["share"]["q50"] >= 1.5))][:16]

    # head-to-head matrix between the most likely finalists
    finalists = sorted(res.candidates, key=lambda c: -res.p_qualify.get(c, 0))[:8]
    sd2 = res.meta.get("runoff_sd_logit", 0.15)
    h2h = [{"a": a, "b": b, "p": rom.win_prob(f2, a, b, sd2)} for a in finalists for b in finalists if a != b]

    hist = state["history"].copy()
    # start the series once the market history covers several candidates
    covered = hist.dropna(subset=["p_win_market"]).groupby("date").candidate.nunique()
    covered = covered[covered >= 3]
    if not covered.empty:
        hist = hist[hist.date >= covered.index.min()]
    hist = hist[hist.candidate.isin(main)]
    polls_fr = state["polls"]["polls_first_round"]
    start = res.asof - dt.timedelta(days=240)
    pf = polls_fr[(polls_fr.end_date >= start) & polls_fr.candidate.isin(main)]
    pf = pf[["end_date", "pollster", "candidate", "share", "scenario_id", "sample_size"]]
    trend = f1.trend[f1.trend.candidate.isin(main)].copy()
    trend = trend.iloc[::2] if len(trend) > 6000 else trend
    house = f1.house[f1.house.candidate.isin(main[:8])]
    sr = state["polls"]["polls_second_round"]
    sr = sr[sr.end_date >= res.asof - dt.timedelta(days=200)]

    feat = alt.features
    altraw = state["altraw"]
    alt_series = []
    if not altraw.empty:
        a = altraw[altraw.candidate.isin(main[:10]) & (pd.to_datetime(altraw.date) >= pd.Timestamp(res.asof - dt.timedelta(days=150)))]
        alt_series = _records(a[a.metric.isin(["views", "articles", "tone", "interest", "posts"])])
    surge = _records(feat[feat.candidate.isin(main[:10]) & (pd.to_datetime(feat.date) >= pd.Timestamp(res.asof - dt.timedelta(days=150)))]
                     [["date", "candidate", "surge", "tone"]]) if not feat.empty else []
    econ_path = config.RAW / "economy.csv"
    econ = pd.read_csv(econ_path) if econ_path.exists() else pd.DataFrame()
    if not econ.empty:
        econ = econ[econ.date >= "2021-01-01"]
    events = state["polls"]["campaign_events"]
    events = events[pd.to_datetime(events.date) >= pd.Timestamp(dt.date(2026, 1, 1))] if not events.empty else events
    scores_path = config.FORECASTS / "scores.json"
    bt_dir = config.DATA / "backtest"
    accuracy = {
        "scores": json.loads(scores_path.read_text()) if scores_path.exists() else {},
        "backtest_summary": json.loads((bt_dir / "winprob_summary.json").read_text())
        if (bt_dir / "winprob_summary.json").exists() else {},
        "backtest": _records(pd.read_csv(bt_dir / "winprob.csv")[["year", "asof", "T", "p_winner", "brier", "brier_uniform"]])
        if (bt_dir / "winprob.csv").exists() else [],
    }
    status_path = config.PROCESSED / "collect_status.json"
    alt_status_path = config.RAW / "altdata_status.csv"
    cal_path = config.PROCESSED / "calibration.json"

    out = {
        "meta": {
            "updated": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            "asof": res.asof, "first_round": config.FIRST_ROUND, "second_round": config.SECOND_ROUND,
            "days_to_vote": res.days_to_vote, "n_sims": res.meta["n"],
            "drift_sd_sqrt": res.meta["drift_sd_sqrt"], "runoff_sd_logit": res.meta["runoff_sd_logit"],
            "p_first_round_win": res.p_first_round_win,
            "n_polls": int(polls_fr[polls_fr.end_date >= start].poll_id.nunique()),
            "n_scenarios": int(polls_fr[polls_fr.end_date >= start].scenario_id.nunique()),
            "last_poll": polls_fr.end_date.max(),
            "ensemble_weight_model": ensemble.W_MODEL,
            "collect_status": json.loads(status_path.read_text()) if status_path.exists() else {},
            "altdata_status": (pd.read_csv(alt_status_path, index_col=0).iloc[:, 0].to_dict()
                               if alt_status_path.exists() else {}),
            "calibration": json.loads(cal_path.read_text()) if cal_path.exists() else {},
            "altdata_model": {"coef": alt.coef, "coef_sd": alt.coef_sd, "n_obs": alt.n_obs,
                              "oos_corr": alt.oos_corr, "oos_rmse_gain": alt.oos_rmse_gain,
                              "sources": alt.sources},
        },
        "main": main,
        "candidates": cand_rows,
        "pairs": _records(res.pairs.head(12)),
        "h2h": h2h, "finalists": finalists,
        "history": _records(hist),
        "polls": _records(pf),
        "trend": _records(trend),
        "house": _records(house),
        "runoff_polls": _records(sr[["end_date", "pollster", "candidate_a", "candidate_b", "share_a"]]) if not sr.empty else [],
        "alt_series": alt_series, "surge": surge,
        "economy": _records(econ),
        "events": _records(events[["date", "text"]]) if not events.empty else [],
        "accuracy": accuracy,
    }
    out = _clean(out)
    config.SITE_OUT.mkdir(exist_ok=True)
    if config.SITE_SRC.exists():
        for f in config.SITE_SRC.iterdir():
            if f.is_file():
                shutil.copy(f, config.SITE_OUT / f.name)
    (config.SITE_OUT / "data").mkdir(exist_ok=True)
    (config.SITE_OUT / "data" / "forecast.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    # small public summary, also committed to the repo
    summary = {"asof": out["meta"]["asof"], "updated": out["meta"]["updated"],
               "candidates": [{k: r[k] for k in ("name", "p_win", "p_win_model", "p_win_market", "p_qualify",
                                                 "p_qualify_model", "p_qualify_market", "p_run")}
                              for r in out["candidates"] if (r["p_win"] or 0) >= 0.001]}
    (config.FORECASTS / "latest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return out
