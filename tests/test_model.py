import datetime as dt

import numpy as np
import pandas as pd
import pytest

from fe27.collect import markets
from fe27.model import ensemble
from fe27.model import firstround as frm
from fe27.model import runoff as rom
from fe27.model import simulate as sim


def synthetic_polls(seed=0):
    """Three-candidate world: when C is absent, 70 % of C's 10 points go to B."""
    rng = np.random.default_rng(seed)
    rows = []
    start = dt.date(2026, 6, 1)
    for k in range(60):
        end = start + dt.timedelta(days=3 * k)
        pid = f"p{k}"
        pollster = ["X", "Y", "Z"][k % 3]
        house = {"X": 1.0, "Y": -1.0, "Z": 0.0}[pollster]
        for scen, with_c in enumerate([True, False]):
            a = 50 + house + rng.normal(0, 0.8)
            b = 25 + rng.normal(0, 0.8) + (0 if with_c else 7)
            c = 10 + rng.normal(0, 0.5)
            d = 15 + (0 if with_c else 3)
            shares = {"Marine Le Pen": a - house * 0, "Jean-Luc Mélenchon": b, "Fabien Roussel": c, "Nathalie Arthaud": d}
            if not with_c:
                shares.pop("Fabien Roussel")
            tot = sum(shares.values())
            for cand, v in shares.items():
                rows.append({"poll_id": pid, "scenario_id": f"{pid}-{scen}", "scenario": scen, "pollster": pollster,
                             "start_date": end - dt.timedelta(days=2), "end_date": end, "sample_size": 1000,
                             "candidate": cand, "share": 100 * v / tot})
    return pd.DataFrame(rows)


def test_scenario_effect_recovered():
    fr = synthetic_polls()
    f = frm.fit(fr, fr.end_date.max())
    # Roussel present in half of the scenarios -> reference presence decided by majority
    d = f.scen["Jean-Luc Mélenchon"]["Fabien Roussel"]
    assert d == pytest.approx(-7 * 100 / 110, abs=2.0)


def test_field_shares_sum_to_100():
    fr = synthetic_polls()
    f = frm.fit(fr, fr.end_date.max())
    out = frm.field_shares(f, ["Marine Le Pen", "Jean-Luc Mélenchon", "Nathalie Arthaud"])
    assert sum(out.values()) == pytest.approx(100)
    assert out["Marine Le Pen"] > out["Jean-Luc Mélenchon"] > out["Nathalie Arthaud"]


def synthetic_runoff():
    rows = []
    for k in range(20):
        end = dt.date(2026, 9, 1) + dt.timedelta(days=4 * k)
        rows.append({"pollster": "X", "start_date": end, "end_date": end, "sample_size": 1000,
                     "candidate_a": "Jean-Luc Mélenchon", "candidate_b": "Marine Le Pen", "share_a": 35, "share_b": 65})
        rows.append({"pollster": "Y", "start_date": end, "end_date": end, "sample_size": 1000,
                     "candidate_a": "Fabien Roussel", "candidate_b": "Marine Le Pen", "share_a": 45, "share_b": 55})
    return pd.DataFrame(rows)


def test_runoff_strengths():
    r = rom.fit(synthetic_runoff())
    p = rom.win_prob(r, "Fabien Roussel", "Jean-Luc Mélenchon")
    assert p > 0.9  # 45 vs 35 against the same opponent
    assert rom.win_prob(r, "Marine Le Pen", "Jean-Luc Mélenchon") > 0.99


def test_simulation_is_coherent():
    fr = synthetic_polls()
    f1 = frm.fit(fr, fr.end_date.max())
    f2 = rom.fit(synthetic_runoff(), fr.end_date.max())
    res = sim.run(f1, f2, {"Fabien Roussel": 0.5}, params=sim.SimParams(n=3000))
    assert sum(res.p_win.values()) == pytest.approx(1.0)
    assert sum(res.p_qualify.values()) == pytest.approx(2.0)
    assert res.p_win["Marine Le Pen"] > 0.5
    assert all(0 <= v <= 1 for v in res.p_run.values())


def test_power_normalise():
    p = markets.power_normalise({"a": 0.6, "b": 0.3, "c": 0.2, "d": 0.1}, 1.0)
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-6)
    # long shots lose relatively more than favourites
    assert p["d"] / 0.1 < p["a"] / 0.6


def test_pool():
    out = ensemble.pool({"a": 0.8, "b": 0.2}, {"a": 0.4, "b": 0.6})
    assert sum(out.values()) == pytest.approx(1.0)
    assert 0.4 < out["a"] < 0.8


def test_blackout_windows():
    from zoneinfo import ZoneInfo
    from fe27.pipeline import in_blackout
    paris = ZoneInfo("Europe/Paris")
    assert in_blackout(dt.datetime(2027, 4, 17, 9, 0, tzinfo=paris))
    assert in_blackout(dt.datetime(2027, 4, 18, 19, 59, tzinfo=paris))
    assert not in_blackout(dt.datetime(2027, 4, 18, 20, 0, tzinfo=paris))
    assert not in_blackout(dt.datetime(2027, 4, 16, 23, 59, tzinfo=paris))
    assert in_blackout(dt.datetime(2027, 5, 1, 12, 0, tzinfo=paris))
