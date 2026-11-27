"""Monte Carlo simulation of both rounds.

Each draw:
 1. draws who is on the ballot (market-implied candidacy probabilities,
    exclusive groups such as Le Pen / Bardella);
 2. draws current support around the poll average (estimation error) and
    adds the alternative-data adjustment;
 3. converts support into first-round shares for that field with the
    empirical transfer matrix estimated from poll scenarios;
 4. adds campaign drift until election day, calibrated on 2017 and 2022
    (error of the poll average as a function of days before the vote),
    in square-root space with fat tails (Student t, 5 df);
 5. sends the top two to a runoff decided by Bradley-Terry strengths from
    head-to-head polls, plus runoff drift, a small historical correction
    for the far right's runoff over-statement by polls, and a coupling
    with the first-round surprise of each finalist.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from . import firstround as frm
from . import runoff as rom

log = logging.getLogger("fe27.sim")


@dataclass
class SimParams:
    n: int = 20000
    seed: int = 2027
    # first-round drift, sqrt(%) units: sd(T) = sqrt(a^2 + b^2 * T)
    drift_a: float = 0.45
    drift_b: float = 0.075
    drift_df: float = 5.0
    # runoff drift, logit units: sd(T) = sqrt(a^2 + (b*T)^2); a = backtest
    # RMSE, b widens it for pairings never seen in a real runoff
    runoff_a: float = 0.09
    runoff_b: float = 0.0013
    runoff_df: float = 5.0
    rn_runoff_bias: float = 0.05    # logit shift against far-right finalists
    bias_shrink: float = 0.6        # share of the historical runoff bias kept
    coupling: float = 0.05          # logit per sd of first-round surprise
    min_run_prob: float = 0.02
    use_calibration: bool = True       # False in leave-one-election-out backtests
    max_stale_days: int = 150          # candidates priced by a market
    max_stale_days_unpriced: int = 45  # others must have been polled recently


def load_calibration(p: SimParams) -> SimParams:
    path = config.PROCESSED / "calibration.json"
    if path.exists():
        cal = json.loads(path.read_text())
        for k in ("drift_a", "drift_b"):
            if k in cal:
                setattr(p, k, float(cal[k]))
        if cal.get("runoff_rmse_logit"):
            p.runoff_a = float(np.sqrt(np.mean([v ** 2 for v in cal["runoff_rmse_logit"].values()])))
        if cal.get("runoff_mean_error_logit"):
            p.rn_runoff_bias = p.bias_shrink * float(np.mean(list(cal["runoff_mean_error_logit"].values())))
    return p


@dataclass
class SimResult:
    asof: dt.date
    days_to_vote: int
    candidates: list[str]
    p_run: dict[str, float]
    p_win: dict[str, float]
    p_qualify: dict[str, float]
    p_first: dict[str, float]
    p_win_if_qualified: dict[str, float]
    share_q: pd.DataFrame          # candidate, q05, q10, q50, q90, q95, mean (when running)
    pairs: pd.DataFrame            # a, b, prob, p_a_wins
    p_first_round_win: float
    expected_field: dict[str, float]
    meta: dict = field(default_factory=dict)


def candidacy_probs(cands: list[str], market_ballot: dict[str, float]) -> dict[str, float]:
    reg = config.registry()
    out = {}
    for c in cands:
        if c in market_ballot:
            out[c] = float(np.clip(market_ballot[c], 0.0, 1.0))
        else:
            out[c] = float(reg.get(c).run_prior if reg.get(c).known else 0.1)
    return out


def run(fr_fit: frm.FRFit, ro_fit: rom.ROFit, market_ballot: dict[str, float] | None = None,
        adjustments: dict[str, tuple[float, float]] | None = None, params: SimParams | None = None,
        election: dt.date | None = None) -> SimResult:
    p = params or SimParams()
    if p.use_calibration:
        p = load_calibration(p)
    reg = config.registry()
    rng = np.random.default_rng(p.seed)
    asof = fr_fit.asof
    election = election or config.FIRST_ROUND
    T = max((election - asof).days, 0)
    market_ballot = market_ballot or {}
    adjustments = adjustments or {}

    def eligible(c):
        stale = (asof - fr_fit.last_seen[c]).days
        if reg.get(c).group:
            return True
        if c in market_ballot:
            return stale <= p.max_stale_days
        return stale <= p.max_stale_days_unpriced

    pool = [c for c in fr_fit.candidates if eligible(c)]
    p_run = candidacy_probs(pool, market_ballot)
    pool = [c for c in pool if p_run[c] >= p.min_run_prob or reg.get(c).group]
    C, N = len(pool), p.n
    idx = {c: i for i, c in enumerate(pool)}

    # 1. who runs
    F = rng.random((N, C)) < np.array([p_run[c] for c in pool])
    groups: dict[str, list[str]] = {}
    for c in pool:
        if reg.get(c).group:
            groups.setdefault(reg.get(c).group, []).append(c)
    for members in groups.values():
        pr = np.array([max(p_run[c], 1e-6) for c in members])
        pr = pr / pr.sum()
        pick = rng.choice(len(members), size=N, p=pr)
        for k, c in enumerate(members):
            F[:, idx[c]] = pick == k
    # guarantee at least 4 candidates (never binding in practice)
    few = F.sum(1) < 4
    if few.any():
        top = np.argsort([-fr_fit.level[c] for c in pool])[:4]
        F[np.ix_(few, top)] = True

    # 2. current support
    lvl = np.array([fr_fit.level[c] + adjustments.get(c, (0.0, 0.0))[0] for c in pool])
    se = np.array([np.hypot(fr_fit.level_se[c], adjustments.get(c, (0.0, 0.0))[1]) for c in pool])
    L = lvl + rng.standard_normal((N, C)) * se

    # 3. field-specific shares via transfer matrix
    r = np.array([fr_fit.ref_presence.get(c, 0) for c in pool], float)
    D = np.zeros((C, C))
    for c in pool:
        for j, d in fr_fit.scen.get(c, {}).items():
            if j in idx:
                D[idx[c], idx[j]] = d
    Ff = F.astype(float)
    S = L + (Ff - r) @ D.T
    S = np.where(F, np.maximum(S, 0.2), 0.0)
    # transfers not captured by scenario effects: half to same bloc, half to all
    captured = -(Ff @ D)  # (N, C): votes of absent j already re-allocated by scenario effects
    missing = np.where((~F) & (r[None, :] > 0), np.maximum(L - captured, 0.0), 0.0)
    if missing.any():
        bloc = np.array([reg.get(c).bloc for c in pool])
        M = (bloc[:, None] == bloc[None, :]).astype(float)
        tot = S.sum(1, keepdims=True)
        S_new = S + 0.5 * missing.sum(1, keepdims=True) * S / np.maximum(tot, 1e-9)
        bloc_tot = S @ M                       # (N, C): present share in j's bloc
        has = bloc_tot > 1e-9
        to_bloc = np.where(has, 0.5 * missing / np.where(has, bloc_tot, 1.0), 0.0)
        S_new += S * (to_bloc @ M)
        orphan = np.where(~has, 0.5 * missing, 0.0).sum(1, keepdims=True)
        S_new += orphan * S / np.maximum(tot, 1e-9)
        S = S_new
    S = 100 * S / S.sum(1, keepdims=True)

    # 4. drift to election day (sqrt space, fat tails)
    sd1 = np.sqrt(p.drift_a ** 2 + p.drift_b ** 2 * T)
    tdraw = rng.standard_t(p.drift_df, (N, C)) * np.sqrt((p.drift_df - 2) / p.drift_df)
    root = np.sqrt(S) + sd1 * tdraw
    S1 = np.where(F, np.maximum(root, 0.0) ** 2, 0.0)
    S1 = 100 * S1 / S1.sum(1, keepdims=True)

    # 5. first round outcome
    order = np.argsort(-S1, axis=1)
    a, b = order[:, 0], order[:, 1]
    rows = np.arange(N)
    majority = S1[rows, a] > 50

    # 6. runoff
    strengths = rom.draw_strengths(ro_fit, pool, N, rng)
    fr_flag = np.array([float(reg.get(c).bloc == "far_right") for c in pool])
    sd2 = np.sqrt(p.runoff_a ** 2 + (p.runoff_b * T) ** 2)
    polled = np.zeros((C, C), bool)
    for pair in ro_fit.polled_pairs:
        x, y = tuple(pair)
        if x in idx and y in idx:
            polled[idx[x], idx[y]] = polled[idx[y], idx[x]] = True
    extra = np.where(polled[a, b], 0.0, ro_fit.params.pair_extra_sd)
    margin = (strengths[rows, a] - strengths[rows, b]
              - p.rn_runoff_bias * (fr_flag[a] - fr_flag[b])
              + p.coupling * (tdraw[rows, a] - tdraw[rows, b])
              + rng.standard_t(p.runoff_df, N) * np.sqrt((p.runoff_df - 2) / p.runoff_df)
              * np.sqrt(sd2 ** 2 + extra ** 2))
    winner = np.where(majority | (margin > 0), a, b)

    # 7. aggregate
    def freq(ix):
        cnt = np.bincount(ix, minlength=C) / N
        return {c: float(cnt[idx[c]]) for c in pool}

    p_win = freq(winner)
    p_first = freq(a)
    qual = np.bincount(np.concatenate([a, b]), minlength=C) / N
    p_qualify = {c: float(qual[idx[c]]) for c in pool}
    p_wq = {c: (p_win[c] / p_qualify[c] if p_qualify[c] > 0.005 else float("nan")) for c in pool}
    q_rows = []
    for c in pool:
        x = S1[F[:, idx[c]], idx[c]]
        if len(x) < 50:
            continue
        q = np.percentile(x, [5, 10, 25, 50, 75, 90, 95])
        q_rows.append({"candidate": c, "q05": q[0], "q10": q[1], "q25": q[2], "q50": q[3], "q75": q[4],
                       "q90": q[5], "q95": q[6], "mean": float(x.mean()), "now": float(np.median(S[F[:, idx[c]], idx[c]]))})
    share_q = pd.DataFrame(q_rows).sort_values("q50", ascending=False)
    key = np.minimum(a, b) * C + np.maximum(a, b)
    pair_rows = []
    for k in np.unique(key):
        m = key == k
        i, j = divmod(int(k), C)
        ci, cj = pool[i], pool[j]
        pair_rows.append({"a": ci, "b": cj, "prob": float(m.mean()),
                          "p_a_wins": float((winner[m] == i).mean()), "polled": bool(polled[i, j])})
    pairs = pd.DataFrame(pair_rows).sort_values("prob", ascending=False).reset_index(drop=True)
    likely = []
    for c in pool:
        g = reg.get(c).group
        if g:
            if c == max(groups[g], key=lambda m: p_run[m]):
                likely.append(c)
        elif p_run[c] >= 0.5:
            likely.append(c)
    expected = frm.field_shares(fr_fit, likely)
    return SimResult(asof=asof, days_to_vote=T, candidates=pool, p_run=p_run, p_win=p_win,
                     p_qualify=p_qualify, p_first=p_first, p_win_if_qualified=p_wq, share_q=share_q,
                     pairs=pairs, p_first_round_win=float(majority.mean()), expected_field=expected,
                     meta={"n": N, "drift_sd_sqrt": float(sd1), "runoff_sd_logit": float(sd2)})
