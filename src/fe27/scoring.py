"""Grade the published forecasts once the results are known.

Reads the append-only journal (data/forecasts/ledger.csv) and the official
results (config/results.yaml) and writes data/forecasts/scores.json.

Scores, for each source (model, prediction markets, combined) and each day:

* Brier score of the winner forecast: sum over candidates of
  (p_c - 1[c won])^2, plus an "other" bucket for the probability mass not
  given to listed candidates. 0 is perfect, 2 is maximally wrong; a uniform
  forecast over K candidates scores 1 - 1/K.
* Log score: -ln p(winner). Punishes confident misses much harder.
* Qualification: mean binary Brier of P(qualify) over candidates, and
  -ln of the probabilities given to the two actual finalists.
* First-round shares (model only): absolute error of the median and
  coverage of the 80% interval (q10-q90), which should be close to 80%.

Lower is better for every score. The comparison that matters is between
sources on the same days, and against the naive baselines.
"""
from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pandas as pd
import yaml

from . import config, ledger

SOURCES = ("model", "market", "combined")
BUCKETS = [(121, 10_000, "plus de 120 jours"), (61, 120, "61-120 jours"), (31, 60, "31-60 jours"),
           (8, 30, "8-30 jours"), (0, 7, "dernière semaine")]
EPS = 1e-3


def load_results() -> dict:
    with open(config.CONFIG_DIR / "results.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def brier_multiclass(probs: dict[str, float], winner: str) -> float:
    listed = {c: (0.0 if p is None or (isinstance(p, float) and math.isnan(p)) else float(p))
              for c, p in probs.items()}
    other = max(0.0, 1.0 - sum(listed.values()))
    score = sum((p - (c == winner)) ** 2 for c, p in listed.items())
    score += (other - (winner not in listed)) ** 2
    return float(score)


def log_score(p: float | None) -> float:
    p = 0.0 if p is None or (isinstance(p, float) and math.isnan(p)) else float(p)
    return float(-math.log(max(p, EPS)))


def _bucket(days: int) -> str:
    for lo, hi, label in BUCKETS:
        if lo <= days <= hi:
            return label
    return BUCKETS[-1][2]


def score(led: pd.DataFrame | None = None, results: dict | None = None) -> dict:
    led = ledger.load() if led is None else led
    results = load_results() if results is None else results
    fr = results.get("first_round") or {}
    sr = results.get("second_round") or {}
    shares = fr.get("shares") or {}
    finalists = sr.get("finalists") or []
    winner = sr.get("winner")
    vote_day = fr.get("date") or config.FIRST_ROUND
    vote_day = vote_day if isinstance(vote_day, dt.date) else dt.date.fromisoformat(str(vote_day))

    out: dict = {
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_days": int(led.date.nunique()) if not led.empty else 0,
        "first_date": led.date.min() if not led.empty else None,
        "last_date": led.date.max() if not led.empty else None,
        "model_versions": sorted(led.model_version.dropna().astype(str).unique().tolist()) if not led.empty else [],
        "status": "final" if winner else ("first_round" if finalists or shares else "pending"),
    }
    if led.empty:
        return out
    # forecasts made on or after the vote are not forecasts
    led = led[pd.to_datetime(led.date).dt.date < vote_day].copy()
    led["days_before"] = (pd.Timestamp(vote_day) - pd.to_datetime(led.date)).dt.days
    days = led.groupby("date")

    if winner:
        daily = []
        for d, g in days:
            row = {"date": d, "days_before": int(g.days_before.iloc[0])}
            for s in SOURCES:
                probs = dict(zip(g.candidate, g[f"p_win_{s}"]))
                if all(pd.isna(v) for v in probs.values()):
                    continue
                row[f"brier_{s}"] = brier_multiclass(probs, winner)
                row[f"log_{s}"] = log_score(probs.get(winner))
                row[f"p_winner_{s}"] = probs.get(winner)
            row["brier_uniform"] = brier_multiclass({c: 1 / len(g) for c in g.candidate}, winner)
            daily.append(row)
        out["winner"] = _summarise(pd.DataFrame(daily), winner)

    if finalists:
        daily = []
        for d, g in days:
            row = {"date": d, "days_before": int(g.days_before.iloc[0])}
            o = g.candidate.isin(finalists).astype(float)
            for s in SOURCES:
                p = g[f"p_qualify_{s}"]
                if p.isna().all():
                    continue
                p = p.fillna(0.0).clip(0, 1)
                row[f"brier_{s}"] = float(((p - o) ** 2).mean())
                pq = dict(zip(g.candidate, p))
                row[f"log_{s}"] = float(sum(log_score(pq.get(f)) for f in finalists))
            daily.append(row)
        out["qualify"] = _summarise(pd.DataFrame(daily), ", ".join(finalists))

    if shares:
        rows = led[led.candidate.isin(shares.keys()) & led.share_q50.notna()].copy()
        rows["actual"] = rows.candidate.map(shares)
        rows["abs_err"] = (rows.share_q50 - rows.actual).abs()
        rows["covered"] = (rows.actual >= rows.share_q10) & (rows.actual <= rows.share_q90)
        rows["bucket"] = rows.days_before.map(_bucket)
        out["shares"] = {
            "mae": float(rows.abs_err.mean()),
            "coverage_80": float(rows.covered.mean()),
            "by_horizon": {b: {"mae": float(g.abs_err.mean()), "coverage_80": float(g.covered.mean())}
                           for b, g in rows.groupby("bucket")},
            "by_candidate": {c: {"mae": float(g.abs_err.mean()), "actual": float(g.actual.iloc[0])}
                             for c, g in rows.groupby("candidate")},
        }
    return out


def _summarise(daily: pd.DataFrame, outcome: str) -> dict:
    res = {"outcome": outcome, "daily": daily.replace({np.nan: None}).to_dict(orient="records")}
    for s in SOURCES:
        col = f"brier_{s}"
        if col not in daily or daily[col].isna().all():
            continue
        d = daily.dropna(subset=[col])
        res[s] = {
            "brier_mean": float(d[col].mean()),
            "log_mean": float(d[f"log_{s}"].mean()),
            "brier_last": float(d.sort_values("date")[col].iloc[-1]),
            "by_horizon": {b: float(g[col].mean()) for b, g in d.assign(b=d.days_before.map(_bucket)).groupby("b")},
        }
    if "brier_uniform" in daily:
        res["uniform_brier_mean"] = float(daily.brier_uniform.mean())
        for s in SOURCES:
            if s in res and res["uniform_brier_mean"] > 0:
                # Brier skill score: 1 = perfect, 0 = no better than chance, < 0 = worse
                res[s]["skill_vs_uniform"] = 1 - res[s]["brier_mean"] / res["uniform_brier_mean"]
    return res


def write() -> dict:
    out = score()
    path = config.FORECASTS / "scores.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    return out
