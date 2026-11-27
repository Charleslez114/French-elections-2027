"""Historical backtest on the 2017 and 2022 elections.

The same first-round aggregator and runoff model are re-run "as of" every
week of the last 8 months of each campaign, using only the polls published
by that date, and compared with the official results. This gives:

* the error of the poll average as a function of the days left, used to
  calibrate the campaign drift of the simulation (data/processed/calibration.json);
* a leave-one-election-out check of interval coverage;
* the forecast trajectory of the eventual winner.

Poll sources: Wikipedia (2017, parsed with the same scraper as 2027) and
the NSPPolls open dataset (2022, https://github.com/nsppolls/nsppolls).
"""
from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from . import config
from .collect import polls as pollmod
from .model import firstround as frm
from .model import runoff as rom

log = logging.getLogger("fe27.backtest")
BT = config.DATA / "backtest"

ELECTIONS = {
    2017: {
        "first_round": dt.date(2017, 4, 23),
        "results": {"Macron": 24.01, "Marine Le Pen": 21.30, "Fillon": 20.01, "Jean-Luc Mélenchon": 19.58,
                    "Hamon": 6.36, "Nicolas Dupont-Aignan": 4.70, "Lassalle Résistons!": 1.21,
                    "Philippe Poutou": 1.09, "François Asselineau": 0.92, "Nathalie Arthaud": 0.64,
                    "Cheminade": 0.18},
        "runoff": ("Macron", "Marine Le Pen", 66.10),
        "winner": "Macron",
    },
    2022: {
        "first_round": dt.date(2022, 4, 10),
        "results": {"Emmanuel Macron": 27.85, "Marine Le Pen": 23.15, "Jean-Luc Mélenchon": 21.95,
                    "Éric Zemmour": 7.07, "Valérie Pécresse": 4.78, "Yannick Jadot": 4.63,
                    "Jean Lassalle": 3.13, "Fabien Roussel": 2.28, "Nicolas Dupont-Aignan": 2.06,
                    "Anne Hidalgo": 1.75, "Philippe Poutou": 0.77, "Nathalie Arthaud": 0.56},
        "runoff": ("Emmanuel Macron", "Marine Le Pen", 58.55),
        "winner": "Emmanuel Macron",
    },
}


def load_2017() -> tuple[pd.DataFrame, pd.DataFrame]:
    fr = pd.read_csv(BT / "polls_2017_first_round.csv")
    sr = pd.read_csv(BT / "polls_2017_second_round.csv")
    for d in (fr, sr):
        for c in ("start_date", "end_date"):
            d[c] = pd.to_datetime(d[c]).dt.date
    return fr, sr


def load_2022() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(BT / "nsppolls_2022.csv")
    reg = config.registry()
    raw["candidate"] = raw.candidat.map(lambda x: reg.resolve(x) if x != "autre" else None)
    raw = raw.dropna(subset=["candidate"])
    raw["pollster"] = raw.nom_institut.map(pollmod.normalise_pollster)
    raw["start_date"] = pd.to_datetime(raw.debut_enquete).dt.date
    raw["end_date"] = pd.to_datetime(raw.fin_enquete).dt.date
    raw["sample_size"] = raw.echantillon
    raw["hyp"] = raw.hypothese.fillna("base").astype(str)
    fr = raw[raw.tour == "Premier tour"].copy()
    fr["poll_id"] = fr["id"]
    fr["scenario_id"] = fr["id"] + "-" + fr["hyp"]
    fr["share"] = fr.intentions
    fr = fr[["poll_id", "scenario_id", "pollster", "start_date", "end_date", "sample_size", "candidate", "share"]]
    tot = fr.groupby("scenario_id").share.transform("sum")
    fr = fr[(tot > 85) & (tot < 115)]
    sr_raw = raw[raw.tour == "Deuxième tour"]
    rows = []
    for sid, g in sr_raw.groupby(["id", "hyp"]):
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        s = a.intentions + b.intentions
        rows.append({"pollster": a.pollster, "start_date": a.start_date, "end_date": a.end_date,
                     "sample_size": a.sample_size, "candidate_a": a.candidate, "candidate_b": b.candidate,
                     "share_a": 100 * a.intentions / s, "share_b": 100 * b.intentions / s})
    return fr.reset_index(drop=True), pd.DataFrame(rows)


def _runoff_share(fit_: rom.ROFit, a: str, b: str) -> float | None:
    if a not in fit_.strength or b not in fit_.strength:
        return None
    m = fit_.strength[a] - fit_.strength[b]
    return 100 / (1 + np.exp(-m))


def run(step_days: int = 7, horizon_days: int = 245, params: frm.FRParams | None = None) -> dict:
    loaders = {2017: load_2017, 2022: load_2022}
    err_rows, ro_rows = [], []
    for year, spec in ELECTIONS.items():
        fr, sr = loaders[year]()
        e_day = spec["first_round"]
        res = spec["results"]
        field = [c for c in res if c in set(fr.candidate)]
        for T in range(horizon_days, 1, -step_days):
            asof = e_day - dt.timedelta(days=T)
            if fr[fr.end_date <= asof].empty:
                continue
            try:
                f = frm.fit(fr, asof, params)
            except ValueError:
                continue
            avail = [c for c in field if c in f.level]
            if len(avail) < len(field) - 2:
                continue
            pred = frm.field_shares(f, avail)
            for c in avail:
                err_rows.append({"year": year, "T": T, "asof": asof, "candidate": c, "pred": pred[c],
                                 "actual": res[c], "err_pts": res[c] - pred[c],
                                 "err_sqrt": np.sqrt(res[c]) - np.sqrt(pred[c])})
            a, b, actual = spec["runoff"]
            rf = rom.fit(sr, asof)
            sh = _runoff_share(rf, a, b)
            if sh is not None:
                ro_rows.append({"year": year, "T": T, "pred": sh, "actual": actual,
                                "err_logit": np.log(actual / (100 - actual)) - np.log(sh / (100 - sh))})
    err = pd.DataFrame(err_rows)
    ro = pd.DataFrame(ro_rows)
    err.to_csv(BT / "errors_first_round.csv", index=False)
    ro.to_csv(BT / "errors_runoff.csv", index=False)
    return summarise(err, ro)


def fit_drift(err: pd.DataFrame) -> tuple[float, float]:
    """E[e^2] = a^2 + b^2 T, in sqrt(%) units (least squares on squared errors,
    one equal weight per as-of date so that each campaign week counts once)."""
    g = err.groupby(["year", "T"]).err_sqrt.apply(lambda x: float(np.mean(x ** 2))).reset_index()
    X = np.column_stack([np.ones(len(g)), g["T"].to_numpy(float)])
    coef, *_ = np.linalg.lstsq(X, g.err_sqrt.to_numpy(), rcond=None)
    a2, b2 = max(coef[0], 0.05 ** 2), max(coef[1], 1e-5)
    return float(np.sqrt(a2)), float(np.sqrt(b2))


def summarise(err: pd.DataFrame, ro: pd.DataFrame) -> dict:
    a, b = fit_drift(err)
    out = {"drift_a": a, "drift_b": b, "n_errors": int(len(err)), "elections": sorted(err.year.unique().tolist())}
    # leave-one-election-out coverage of the 80% interval (Gaussian approx.)
    cov = {}
    for y in out["elections"]:
        a_y, b_y = fit_drift(err[err.year != y])
        e = err[err.year == y]
        sd = np.sqrt(a_y ** 2 + b_y ** 2 * e["T"])
        cov[str(y)] = float((np.abs(e.err_sqrt) <= 1.2816 * sd).mean())
    out["loo_coverage_80"] = cov
    by_h = (err.assign(h=pd.cut(err["T"], [0, 30, 60, 120, 180, 250], labels=["0-30", "31-60", "61-120", "121-180", "181-245"]))
            .groupby(["year", "h"], observed=True).err_pts.apply(lambda x: float(np.mean(np.abs(x)))).unstack(0))
    out["mae_points_by_horizon"] = {str(k): {str(y): round(v, 2) for y, v in row.items()} for k, row in by_h.iterrows()}
    if not ro.empty:
        out["runoff_mean_error_logit"] = {str(y): float(g.err_logit.mean()) for y, g in ro.groupby("year")}
        out["runoff_rmse_logit"] = {str(y): float(np.sqrt((g.err_logit ** 2).mean())) for y, g in ro.groupby("year")}
    (config.PROCESSED / "calibration.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def winprob(step_days: int = 7, horizon_days: int = 245, n: int = 4000) -> dict:
    """Full simulation replayed through 2017 and 2022, leave-one-election-out.

    For each campaign week, the two rounds are simulated with the polls
    known that day and with the drift / runoff parameters calibrated on the
    *other* election only, then scored against the real outcome. The final
    list of candidates is taken as known (no candidacy uncertainty), which
    flatters early dates a little."""
    from .model import simulate as sim
    from .scoring import brier_multiclass, log_score

    err = pd.read_csv(BT / "errors_first_round.csv")
    ro = pd.read_csv(BT / "errors_runoff.csv")
    loaders = {2017: load_2017, 2022: load_2022}
    rows = []
    for year, spec in ELECTIONS.items():
        a, b = fit_drift(err[err.year != year])
        other = ro[ro.year != year]
        params = sim.SimParams(n=n, use_calibration=False, drift_a=a, drift_b=b,
                               runoff_a=float(np.sqrt((other.err_logit ** 2).mean())),
                               rn_runoff_bias=0.6 * float(other.err_logit.mean()))
        fr, sr = loaders[year]()
        e_day, winner = spec["first_round"], spec["winner"]
        finalists = sorted(spec["results"], key=lambda c: -spec["results"][c])[:2]
        field = [c for c in spec["results"] if c in set(fr.candidate)]
        for T in range(horizon_days, 1, -step_days):
            asof = e_day - dt.timedelta(days=T)
            try:
                f1 = frm.fit(fr, asof)
            except ValueError:
                continue
            avail = [c for c in field if c in f1.level]
            if winner not in avail or len(avail) < len(field) - 2:
                continue
            ballot = {c: (1.0 if c in avail else 0.0) for c in f1.candidates}
            res = sim.run(f1, rom.fit(sr, asof), ballot, None, params, election=e_day)
            rows.append({
                "year": year, "T": T, "asof": asof,
                "p_winner": res.p_win.get(winner, 0.0),
                "brier": brier_multiclass(res.p_win, winner),
                "log": log_score(res.p_win.get(winner)),
                "brier_uniform": brier_multiclass({c: 1 / len(avail) for c in avail}, winner),
                "p_finalists": float(np.mean([res.p_qualify.get(f, 0.0) for f in finalists])),
                "favourite": max(res.p_win, key=res.p_win.get),
            })
    df = pd.DataFrame(rows)
    df.to_csv(BT / "winprob.csv", index=False)
    summary = {}
    for year, g in df.groupby("year"):
        summary[str(year)] = {
            "winner": ELECTIONS[year]["winner"],
            "brier_mean": float(g.brier.mean()), "uniform_brier_mean": float(g.brier_uniform.mean()),
            "skill_vs_uniform": float(1 - g.brier.mean() / g.brier_uniform.mean()),
            "log_mean": float(g.log.mean()),
            "p_winner_mean": float(g.p_winner.mean()),
            "p_winner_at": {str(t): float(g.loc[(g["T"] - t).abs().idxmin(), "p_winner"]) for t in (140, 90, 60, 30, 7)},
            "share_of_weeks_winner_favourite": float((g.favourite == ELECTIONS[year]["winner"]).mean()),
            "p_finalists_mean": float(g.p_finalists.mean()),
            "n_weeks": int(len(g)),
        }
    (BT / "winprob_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run(), indent=2, default=str))
