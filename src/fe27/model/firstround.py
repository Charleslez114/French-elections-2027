"""First-round poll aggregation.

For each candidate c we fit a penalised weighted regression on every poll
scenario in which c was tested:

    share_i = f_c(t_i) + h_c[pollster_i] + sum_j d_cj * (present_ij - r_j) + e_i

* f_c(t)  smooth trend (linear B-spline with a second-difference penalty,
          i.e. a P-spline), read as c's share in the *reference field*;
* h_c     house effect of each pollster (ridge-shrunk towards zero, so the
          average pollster is taken as unbiased);
* d_cj    scenario effect: change in c's share when candidate j is in the
          field. French pollsters test several fields in the same survey,
          so d_cj is identified mostly *within* a poll (same respondents,
          different list of names): it is an empirical vote-transfer matrix.
* r_j     reference presence of j (1 if j appears in most recent scenarios).

Observation weights combine sampling variance (with a design effect for
quota/online samples), a floor for non-sampling error, and a 1/sqrt(K)
discount for the K scenarios of a same survey, which share respondents.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config


@dataclass
class FRParams:
    window_days: int = 240        # polls used for the fit
    knot_days: int = 14           # spacing of spline knots
    lam_trend: float = 3.0        # second-difference penalty (tuned on 2017/2022)
    lam_house: float = 3.0        # ridge on house effects
    lam_scen: float = 0.2         # ridge on scenario effects
    deff: float = 1.8             # design effect of quota/online samples
    nonsampling_sd: float = 1.0   # points, floor of poll error
    min_obs: int = 4              # below this, fall back to a weighted mean
    min_switch: int = 3           # min. rows with and without j to estimate d_cj
    ref_days: int = 30            # window defining the reference field
    stale_days: int = 21          # not polled for longer: freeze level, widen se


@dataclass
class FRFit:
    asof: dt.date
    candidates: list[str]
    ref_presence: dict[str, int]
    level: dict[str, float]              # f_c(asof), points
    level_se: dict[str, float]
    trend: pd.DataFrame                  # date, candidate, share, se
    scen: dict[str, dict[str, float]]    # scen[c][j] = d_cj
    house: pd.DataFrame                  # candidate, pollster, effect
    n_obs: dict[str, int]
    last_seen: dict[str, dt.date]
    resid_sd: dict[str, float] = field(default_factory=dict)


def _hat_basis(t: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Linear B-spline (hat function) basis, shape (len(t), len(knots))."""
    B = np.zeros((len(t), len(knots)))
    t = np.clip(t, knots[0], knots[-1])
    idx = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(knots) - 2)
    left, right = knots[idx], knots[idx + 1]
    w = (t - left) / (right - left)
    B[np.arange(len(t)), idx] = 1 - w
    B[np.arange(len(t)), idx + 1] = w
    return B


def reference_presence(polls: pd.DataFrame, asof: dt.date, days: int) -> dict[str, int]:
    recent = polls[(polls.end_date <= asof) & (polls.end_date > asof - dt.timedelta(days=days))]
    if recent.scenario_id.nunique() < 5:
        recent = polls[polls.end_date <= asof]
        recent = recent[recent.end_date >= sorted(recent.end_date.unique())[-min(8, recent.end_date.nunique())]]
    n_scen = recent.scenario_id.nunique()
    freq = recent.groupby("candidate").scenario_id.nunique() / max(n_scen, 1)
    return {c: int(f >= 0.5) for c, f in freq.items()}


def fit(polls: pd.DataFrame, asof: dt.date | None = None, params: FRParams | None = None) -> FRFit:
    p = params or FRParams()
    asof = asof or polls.end_date.max()
    start = asof - dt.timedelta(days=p.window_days)
    df = polls[(polls.end_date <= asof) & (polls.end_date >= start)].copy()
    if df.empty:
        raise ValueError(f"no polls in window ending {asof}")
    # Field midpoint is the best guess of when opinions were measured.
    mid = pd.to_datetime(df.start_date) + (pd.to_datetime(df.end_date) - pd.to_datetime(df.start_date)) / 2
    df["t"] = (mid - pd.Timestamp(start)).dt.days.astype(float)
    T = float((asof - start).days)
    knots = np.arange(0, T + p.knot_days, p.knot_days, dtype=float)
    knots[-1] = max(knots[-1], T)
    if knots[-1] < T:
        knots = np.append(knots, T)

    presence = (df.assign(v=1).pivot_table(index="scenario_id", columns="candidate", values="v",
                                            aggfunc="max", fill_value=0))
    ref = reference_presence(df, asof, p.ref_days)
    k_per_poll = df.groupby("poll_id").scenario_id.nunique()
    df["k"] = df.poll_id.map(k_per_poll)
    n = df.sample_size.fillna(1000).clip(300, 5000)
    pr = (df.share.clip(1, 99) / 100)
    var = p.deff * pr * (1 - pr) / n * 1e4 + p.nonsampling_sd ** 2
    df["w"] = 1.0 / var / np.sqrt(df.k)

    pollsters = sorted(df.pollster.unique())
    cands = sorted(df.candidate.unique())
    level, level_se, n_obs, scen, resid_sd, last_seen = {}, {}, {}, {}, {}, {}
    trend_rows, house_rows = [], []
    grid_t = np.arange(0, T + 1, 1.0)
    grid_dates = [start + dt.timedelta(days=int(d)) for d in grid_t]
    Bg = _hat_basis(grid_t, knots)

    for c in cands:
        d = df[df.candidate == c]
        n_obs[c] = len(d)
        last_seen[c] = d.end_date.max()
        y = d.share.to_numpy(float)
        w = d.w.to_numpy(float)
        if len(d) < p.min_obs:
            age = (asof - d.end_date).apply(lambda x: x.days).to_numpy(float)
            ww = w * np.exp(-age / 30)
            m = float(np.sum(ww * y) / np.sum(ww))
            level[c] = m
            level_se[c] = 3.0
            scen[c] = {}
            resid_sd[c] = np.nan
            continue
        B = _hat_basis(d.t.to_numpy(float), knots)
        # keep only the knots supported by data (+ neighbours) to avoid
        # extrapolating far before the candidate first appeared
        support = np.where(B.sum(0) > 0)[0]
        k0, k1 = max(support.min() - 1, 0), min(support.max() + 1, len(knots) - 1)
        kk = np.arange(k0, len(knots))  # always extend to asof
        B = B[:, kk]
        H = pd.get_dummies(d.pollster).reindex(columns=pollsters, fill_value=0).to_numpy(float)
        # scenario effects
        pres = presence.loc[d.scenario_id]
        js = []
        for j in presence.columns:
            if j == c:
                continue
            col = pres[j].to_numpy()
            if col.sum() >= p.min_switch and (1 - col).sum() >= p.min_switch:
                js.append(j)
        S = np.column_stack([pres[j].to_numpy(float) - ref.get(j, 0) for j in js]) if js else np.zeros((len(d), 0))
        X = np.hstack([B, H, S])
        nb, nh, ns = B.shape[1], H.shape[1], S.shape[1]
        P = np.zeros((X.shape[1], X.shape[1]))
        if nb >= 3:
            D2 = np.diff(np.eye(nb), 2, axis=0)
            P[:nb, :nb] = p.lam_trend * D2.T @ D2
        P[:nb, :nb] += 1e-4 * np.eye(nb)
        P[nb:nb + nh, nb:nb + nh] = p.lam_house * np.eye(nh)
        P[nb + nh:, nb + nh:] = p.lam_scen * np.eye(ns)
        XtW = X.T * w
        A = XtW @ X + P
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            Ainv = np.linalg.pinv(A)
        beta = Ainv @ (XtW @ y)
        r = y - X @ beta
        edf = float(np.trace(Ainv @ (XtW @ X)))
        s2 = float(np.sum(w * r ** 2) / max(len(y) - edf, 1.0))
        s2 = max(s2, 0.5)  # weights are already in points^-2: s2 ~ 1 if well specified
        cov = s2 * Ainv
        bt = beta[:nb]
        Bgc = Bg[:, kk]
        f = Bgc @ bt
        f_se = np.sqrt(np.einsum("ij,jk,ik->i", Bgc, cov[:nb, :nb], Bgc))
        first_t = d.t.min()
        last_t = float((last_seen[c] - start).days)
        stale = (asof - last_seen[c]).days
        # do not extrapolate a trend beyond the last poll testing c
        end_t = T if stale <= p.stale_days else last_t
        keep = (grid_t >= max(first_t - p.knot_days, 0)) & (grid_t <= end_t)
        for gi in np.where(keep)[0]:
            trend_rows.append((grid_dates[gi], c, float(f[gi]), float(f_se[gi])))
        gi_end = int(min(end_t, T))
        level[c] = float(f[gi_end])
        # stale candidates (not polled lately) get extra uncertainty
        level_se[c] = float(np.sqrt(f_se[gi_end] ** 2 + (max(stale - p.stale_days, 0) / 30) ** 2))
        scen[c] = {j: float(beta[nb + nh + i]) for i, j in enumerate(js)}
        for i, k in enumerate(pollsters):
            if H[:, i].sum() > 0:
                house_rows.append((c, k, float(beta[nb + i]), int(H[:, i].sum())))
        resid_sd[c] = float(np.sqrt(np.average(r ** 2, weights=w)))

    trend = pd.DataFrame(trend_rows, columns=["date", "candidate", "share", "se"])
    _group_proxies(level, level_se, trend, last_seen, asof, p)
    house = pd.DataFrame(house_rows, columns=["candidate", "pollster", "effect", "n"])
    return FRFit(asof=asof, candidates=cands, ref_presence=ref, level=level, level_se=level_se,
                 trend=trend, scen=scen, house=house, n_obs=n_obs, last_seen=last_seen, resid_sd=resid_sd)


def _group_proxies(level, level_se, trend, last_seen, asof, p: FRParams) -> None:
    """A stale member of an exclusive group (Bardella for the RN) is scaled
    from the active member: current level x ratio when both were last
    measured. Captures 'the RN candidate moves with the RN'."""
    reg = config.registry()
    groups: dict[str, list[str]] = {}
    for c in level:
        g = reg.get(c).group
        if g:
            groups.setdefault(g, []).append(c)
    for members in groups.values():
        active = [c for c in members if (asof - last_seen[c]).days <= p.stale_days]
        if len(active) != 1:
            continue
        a = active[0]
        ta = trend[trend.candidate == a].set_index("date").share
        for b in members:
            if b == a or b not in last_seen:
                continue
            tb = trend[trend.candidate == b].set_index("date").share
            common = ta.index.intersection(tb.index)
            if len(common) == 0:
                continue
            last = max(common)
            ratio = tb[last] / max(ta[last], 1e-6)
            level[b] = level[a] * ratio
            level_se[b] = float(np.sqrt(level_se[a] ** 2 + (0.08 * level[b]) ** 2 + 1.0))


def field_shares(fitres: FRFit, field: list[str], level: dict[str, float] | None = None) -> dict[str, float]:
    """Deterministic expected shares (sum 100) for a given list of candidates."""
    lv = level or fitres.level
    reg = config.registry()
    present = set(field)
    out = {}
    for c in field:
        s = lv[c]
        for j, d in fitres.scen.get(c, {}).items():
            s += d * ((j in present) - fitres.ref_presence.get(j, 0))
        out[c] = s
    # absent reference candidates whose transfers are not captured
    for j, r in fitres.ref_presence.items():
        if r and j not in present and j in lv:
            captured = sum(-fitres.scen.get(c, {}).get(j, 0.0) for c in field)
            missing = max(lv[j] - captured, 0.0)
            same = [c for c in field if reg.get(c).bloc == reg.get(j).bloc]
            tot_same = sum(max(out[c], 0.1) for c in same)
            tot = sum(max(out[c], 0.1) for c in field)
            for c in field:
                g = 0.5 * missing * max(out[c], 0.1) / tot
                if same and tot_same > 0:
                    g += 0.5 * missing * (max(out[c], 0.1) / tot_same if c in same else 0.0)
                else:
                    g += 0.5 * missing * max(out[c], 0.1) / tot
                out[c] += g
    total = sum(max(v, 0.2) for v in out.values())
    return {c: 100 * max(v, 0.2) / total for c, v in out.items()}
