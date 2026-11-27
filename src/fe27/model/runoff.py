"""Second-round model: Bradley-Terry strengths fitted on head-to-head polls.

For a runoff poll between A and B (share of expressed votes):

    logit(share_A) = s_A - s_B + g_k * (fr_A - fr_B) + e

s_c is a candidate's runoff strength, g_k the lean of pollster k towards
far-right candidates (fr = 1 for far-right), shrunk to zero. Strengths are
shrunk towards the mean of the candidate's bloc (empirical Bayes), so a
candidate never tested head-to-head (e.g. a new entrant) inherits the
bloc's typical strength, with a wide uncertainty. Old polls are discounted
with an exponential half-life.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config


@dataclass
class ROParams:
    window_days: int = 420
    half_life: float = 75.0
    deff: float = 1.8
    nonsampling_sd: float = 0.04   # logit units (~1 point)
    lam_strength: float = 4.0      # ridge towards the bloc mean
    lam_lean: float = 60.0
    prior_sd_unpolled: float = 0.35  # logit sd for candidates without runoff polls
    pair_extra_sd: float = 0.12      # extra sd for pairs never polled together


@dataclass
class ROFit:
    asof: dt.date
    strength: dict[str, float]
    strength_se: dict[str, float]
    polled_pairs: set[frozenset]
    lean: dict[str, float]
    bloc_mean: dict[str, float]
    params: ROParams
    pair_avg: pd.DataFrame
    names: list[str] | None = None
    cov: np.ndarray | None = None


def _logit(p):
    return np.log(p / (1 - p))


def fit(h2h: pd.DataFrame, asof: dt.date | None = None, params: ROParams | None = None) -> ROFit:
    p = params or ROParams()
    reg = config.registry()
    asof = asof or h2h.end_date.max()
    d = h2h[(h2h.end_date <= asof) & (h2h.end_date >= asof - dt.timedelta(days=p.window_days))].copy()
    if d.empty:
        return ROFit(asof, {}, {}, set(), {}, {}, p, pd.DataFrame(), [], np.zeros((0, 0)))
    age = d.end_date.apply(lambda x: (asof - x).days).to_numpy(float)
    pa = (d.share_a / 100).clip(0.02, 0.98).to_numpy()
    n = d.sample_size.fillna(1000).clip(300, 5000).to_numpy(float)
    var = p.deff / (n * pa * (1 - pa)) + p.nonsampling_sd ** 2
    w = (0.5 ** (age / p.half_life)) / var
    y = _logit(pa)
    cands = sorted(set(d.candidate_a) | set(d.candidate_b))
    ci = {c: i for i, c in enumerate(cands)}
    pollsters = sorted(d.pollster.unique())
    pi = {k: i for i, k in enumerate(pollsters)}
    fr = {c: float(reg.get(c).bloc == "far_right") for c in cands}
    X = np.zeros((len(d), len(cands) + len(pollsters)))
    for r, (a, b, k) in enumerate(zip(d.candidate_a, d.candidate_b, d.pollster)):
        X[r, ci[a]] += 1
        X[r, ci[b]] -= 1
        X[r, len(cands) + pi[k]] = fr[a] - fr[b]

    def solve(prior_mean: np.ndarray):
        P = np.zeros((X.shape[1], X.shape[1]))
        P[:len(cands), :len(cands)] = p.lam_strength * np.eye(len(cands))
        P[len(cands):, len(cands):] = p.lam_lean * np.eye(len(pollsters))
        m = np.concatenate([prior_mean, np.zeros(len(pollsters))])
        XtW = X.T * w
        A = XtW @ X + P
        Ainv = np.linalg.pinv(A)
        beta = Ainv @ (XtW @ y + P @ m)
        return beta, Ainv

    # Strengths are relative: anchor the far-right / rest contrast with a
    # flat prior first, then shrink towards bloc means (two passes).
    beta, _ = solve(np.zeros(len(cands)))
    s0 = beta[:len(cands)]
    blocs = {c: reg.get(c).bloc for c in cands}
    bloc_mean = {}
    for b in set(blocs.values()):
        members = [ci[c] for c in cands if blocs[c] == b]
        bloc_mean[b] = float(np.mean(s0[members]))
    prior = np.array([bloc_mean[blocs[c]] for c in cands])
    beta, Ainv = solve(prior)
    r = y - X @ beta
    s2 = max(float(np.sum(w * r ** 2) / max(len(y) - 2, 1)), 1.0)
    se = np.sqrt(np.diag(Ainv)[:len(cands)] * s2)
    strength = {c: float(beta[ci[c]]) for c in cands}
    strength_se = {c: float(se[ci[c]]) for c in cands}
    # centre so that the non-far-right average is 0 (only differences matter)
    pairs = {frozenset((a, b)) for a, b in zip(d.candidate_a, d.candidate_b)}
    lean = {k: float(beta[len(cands) + pi[k]]) for k in pollsters}
    recent = d.assign(w=w).groupby(["candidate_a", "candidate_b"]).apply(
        lambda g: pd.Series({"share_a": float(np.average(g.share_a, weights=g.w)), "n_polls": len(g),
                             "last": g.end_date.max()}), include_groups=False).reset_index()
    cov = Ainv[:len(cands), :len(cands)] * s2
    return ROFit(asof, strength, strength_se, pairs, lean, bloc_mean, p, recent, cands, cov)


def strength_of(fit_: ROFit, c: str) -> tuple[float, float]:
    """Strength and sd, with the bloc prior for candidates never polled."""
    if c in fit_.strength:
        return fit_.strength[c], fit_.strength_se[c]
    reg = config.registry()
    b = reg.get(c).bloc
    if b in fit_.bloc_mean:
        m = fit_.bloc_mean[b]
    else:
        non_fr = [v for k, v in fit_.bloc_mean.items() if k != "far_right"]
        m = float(np.mean(non_fr)) if non_fr else 0.0
    return m, fit_.params.prior_sd_unpolled


def diff_var(fit_: ROFit, a: str, b: str) -> float:
    """Variance of s_a - s_b, using the joint covariance when both are fitted."""
    names = fit_.names or []
    if a in names and b in names:
        i, j = names.index(a), names.index(b)
        return float(fit_.cov[i, i] + fit_.cov[j, j] - 2 * fit_.cov[i, j])
    va = fit_.params.prior_sd_unpolled ** 2 if a not in names else 0.05 ** 2
    vb = fit_.params.prior_sd_unpolled ** 2 if b not in names else 0.05 ** 2
    return va + vb


def win_prob(fit_: ROFit, a: str, b: str, horizon_sd: float = 0.0) -> float:
    from scipy.stats import norm
    sa, _ = strength_of(fit_, a)
    sb, _ = strength_of(fit_, b)
    extra = 0.0 if frozenset((a, b)) in fit_.polled_pairs else fit_.params.pair_extra_sd
    sd = np.sqrt(diff_var(fit_, a, b) + extra ** 2 + horizon_sd ** 2)
    return float(norm.cdf((sa - sb) / max(sd, 1e-6)))


def draw_strengths(fit_: ROFit, cands: list[str], n: int, rng: np.random.Generator) -> np.ndarray:
    """Joint draws of runoff strengths, shape (n, len(cands))."""
    out = np.zeros((n, len(cands)))
    names = fit_.names or []
    fitted = [c for c in cands if c in names]
    if fitted:
        idx = [names.index(c) for c in fitted]
        mean = np.array([fit_.strength[c] for c in fitted])
        cov = fit_.cov[np.ix_(idx, idx)]
        # remove the common mode (unidentified level) for numerical stability
        cov = 0.5 * (cov + cov.T) + 1e-9 * np.eye(len(idx))
        draws = rng.multivariate_normal(mean, cov, size=n, method="eigh")
        for k, c in enumerate(fitted):
            out[:, cands.index(c)] = draws[:, k]
    common = out[:, [cands.index(c) for c in fitted]].mean(1) - np.mean(
        [fit_.strength[c] for c in fitted]) if fitted else np.zeros(n)
    for c in cands:
        if c not in names:
            m, sd = strength_of(fit_, c)
            out[:, cands.index(c)] = m + common + rng.normal(0, sd, n)
    return out
