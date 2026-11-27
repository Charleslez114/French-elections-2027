"""From alternative data to a (small, earned) adjustment of the poll nowcast.

1. Attention surge. For every source s and candidate c, x = log(1 + value)
   is standardised against c's own trailing 90-day mean and sd, so that a
   famous judoka and a little-known mayor are comparable; the 7-day mean of
   these z-scores, averaged over the available sources, is c's attention
   surge A_c(t). Press tone T_c(t) is GDELT's 14-day average tone, centred
   across candidates.

2. Does it predict the polls? We regress the 14-day change of the
   *real-time* poll nowcast (the aggregate as it was known on each date)
   on A_c(t) and T_c(t), pooled over candidates, one observation per week.
   The regression is Bayesian ridge with a prior centred on zero effect:
   if alt data has no predictive power, the coefficients stay at zero and
   the forecast is pure polls. Skill is reported out of sample (first 70%
   of dates to fit, last 30% to test).

3. Adjustment. adj_c = beta . x_c(today), capped at +-2 points, with its
   posterior uncertainty added to the nowcast error.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ATTENTION_METRICS = {
    ("wikipedia", "views"), ("gdelt", "articles"), ("google_news", "articles"),
    ("google_trends", "interest"), ("youtube", "views"), ("bluesky", "posts"), ("reddit", "posts"),
}


@dataclass
class AltParams:
    baseline_days: int = 90
    surge_days: int = 7
    tone_days: int = 14
    horizon: int = 14
    prior_sd: float = 0.5      # points per unit of feature: sceptical prior
    noise_sd: float = 1.2      # points, residual sd of 14-day nowcast changes
    cap: float = 2.0
    min_obs: int = 30


@dataclass
class AltResult:
    features: pd.DataFrame                  # date, candidate, surge, tone, + per-source z
    coef: dict[str, float] = field(default_factory=dict)
    coef_sd: dict[str, float] = field(default_factory=dict)
    n_obs: int = 0
    oos_corr: float | None = None
    oos_rmse_gain: float | None = None      # % RMSE reduction vs "no change"
    adjustments: dict[str, tuple[float, float]] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)


def features(alt: pd.DataFrame, p: AltParams | None = None) -> pd.DataFrame:
    p = p or AltParams()
    if alt.empty:
        return pd.DataFrame(columns=["date", "candidate", "surge", "tone"])
    alt = alt.copy()
    alt["date"] = pd.to_datetime(alt.date)
    att = alt[[(s, m) in ATTENTION_METRICS for s, m in zip(alt.source, alt.metric)]]
    zs = []
    for (src, cand), g in att.groupby(["source", "candidate"]):
        s = g.set_index("date").value.sort_index()
        s = s[~s.index.duplicated(keep="last")].asfreq("D")
        x = np.log1p(s)
        base_mean = x.shift(1).rolling(p.baseline_days, min_periods=21).mean()
        base_sd = x.shift(1).rolling(p.baseline_days, min_periods=21).std().clip(lower=0.15)
        z = ((x - base_mean) / base_sd).rolling(p.surge_days, min_periods=3).mean()
        zs.append(z.rename(src).to_frame().assign(candidate=cand))
    if zs:
        zdf = pd.concat(zs).reset_index().rename(columns={"index": "date"})
        zdf = zdf.groupby(["date", "candidate"]).first().reset_index()
        src_cols = [c for c in zdf.columns if c not in ("date", "candidate")]
        zdf["surge"] = zdf[src_cols].mean(axis=1, skipna=True).clip(-4, 4)
    else:
        zdf = pd.DataFrame(columns=["date", "candidate", "surge"])
    tone = alt[(alt.source == "gdelt") & (alt.metric == "tone")]
    if not tone.empty:
        t = (tone.pivot_table(index="date", columns="candidate", values="value").sort_index()
             .asfreq("D").rolling(p.tone_days, min_periods=5).mean())
        t = t.sub(t.mean(axis=1), axis=0)
        t = t.stack().rename("tone").reset_index()
        zdf = zdf.merge(t, on=["date", "candidate"], how="outer")
    else:
        zdf["tone"] = np.nan
    zdf["date"] = pd.to_datetime(zdf.date).dt.date
    return zdf.sort_values(["candidate", "date"]).reset_index(drop=True)


def _posterior(X: np.ndarray, y: np.ndarray, w: np.ndarray, p: AltParams):
    prec = (X.T * w) @ X / p.noise_sd ** 2 + np.eye(X.shape[1]) / p.prior_sd ** 2
    cov = np.linalg.inv(prec)
    mean = cov @ ((X.T * w) @ y) / p.noise_sd ** 2
    return mean, cov


def fit(feat: pd.DataFrame, nowcast: pd.DataFrame, today: dt.date, p: AltParams | None = None) -> AltResult:
    """nowcast: real-time poll levels, columns date, candidate, share."""
    p = p or AltParams()
    res = AltResult(features=feat, sources=[c for c in feat.columns if c not in ("date", "candidate", "surge", "tone")])
    if feat.empty or nowcast.empty:
        return res
    nc = nowcast.copy()
    nc["date"] = pd.to_datetime(nc.date)
    nc = nc.pivot_table(index="date", columns="candidate", values="share").sort_index().asfreq("D").ffill(limit=7)
    fut = nc.shift(-p.horizon) - nc
    target = fut.stack().rename("dy").reset_index()
    level = nc.stack().rename("level").reset_index()
    f = feat.copy()
    f["date"] = pd.to_datetime(f.date)
    d = f.merge(target, on=["date", "candidate"]).merge(level, on=["date", "candidate"])
    cols = ["surge", "tone"]
    d[cols] = d[cols].fillna(0.0)
    d = d.dropna(subset=["dy"])
    # one observation per week to limit overlap of 14-day windows
    d = d[d.date.dt.dayofweek == 0]
    d = d[d.level > 1.0]
    res.n_obs = len(d)
    if len(d) >= p.min_obs:
        w = np.sqrt(d.level.to_numpy() / 10).clip(0.3, 2.0)
        X, y = d[cols].to_numpy(float), d.dy.to_numpy(float)
        mean, cov = _posterior(X, y, w, p)
        res.coef = dict(zip(cols, mean.tolist()))
        res.coef_sd = dict(zip(cols, np.sqrt(np.diag(cov)).tolist()))
        dates = np.sort(d.date.unique())
        cut = dates[int(len(dates) * 0.7)] if len(dates) >= 5 else None
        if cut is not None:
            tr, te = d.date < cut, d.date >= cut
            if tr.sum() >= 10 and te.sum() >= 5:
                m_tr, _ = _posterior(X[tr], y[tr], w[tr], p)
                pred = X[te] @ m_tr
                if np.std(pred) > 1e-9:
                    res.oos_corr = float(np.corrcoef(pred, y[te])[0, 1])
                rmse0 = np.sqrt(np.mean(y[te] ** 2))
                rmse1 = np.sqrt(np.mean((y[te] - pred) ** 2))
                res.oos_rmse_gain = float(100 * (1 - rmse1 / rmse0)) if rmse0 > 0 else None
        latest = f[f.date <= pd.Timestamp(today)].sort_values("date").groupby("candidate").tail(1)
        for _, r in latest.iterrows():
            x = np.array([r.get("surge", 0.0), r.get("tone", 0.0)], float)
            x = np.nan_to_num(x)
            adj = float(np.clip(x @ mean, -p.cap, p.cap))
            sd = float(np.sqrt(x @ cov @ x))
            res.adjustments[r.candidate] = (adj, sd)
    return res
