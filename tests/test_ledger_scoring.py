import pandas as pd
import pytest

from fe27 import ledger, scoring


def block(day, probs):
    rows = [{"date": day, "candidate": c, "p_win": p, "p_win_market": p, "p_win_ensemble": p,
             "p_qualify": min(2 * p, 1), "p_run": 1.0} for c, p in probs.items()]
    return ledger.rows_from_history(rows)


def test_append_only(tmp_path):
    path = tmp_path / "ledger.csv"
    ledger.append(block("2026-12-01", {"A": 0.7, "B": 0.3}), path)
    ledger.append(block("2026-12-02", {"A": 0.6, "B": 0.4}), path)
    # a same-day rerun replaces that day only
    out = ledger.append(block("2026-12-02", {"A": 0.5, "B": 0.5}), path)
    assert set(out.date) == {"2026-12-01", "2026-12-02"}
    assert out[(out.date == "2026-12-01") & (out.candidate == "A")].p_win_model.iloc[0] == 0.7
    assert out[(out.date == "2026-12-02") & (out.candidate == "A")].p_win_model.iloc[0] == 0.5
    # rewriting the past is refused
    with pytest.raises(ledger.LedgerViolation):
        ledger.append(block("2026-12-01", {"A": 0.9, "B": 0.1}), path)


def test_brier():
    assert scoring.brier_multiclass({"A": 1.0, "B": 0.0}, "A") == pytest.approx(0.0)
    assert scoring.brier_multiclass({"A": 0.0, "B": 1.0}, "A") == pytest.approx(2.0)
    assert scoring.brier_multiclass({"A": 0.5, "B": 0.5}, "A") == pytest.approx(0.5)
    # unlisted winner: the missing mass is the "other" bucket
    assert scoring.brier_multiclass({"A": 0.6, "B": 0.2}, "C") == pytest.approx(0.36 + 0.04 + 0.64)


def test_score_pending_and_final():
    led = pd.concat([block("2027-03-01", {"A": 0.7, "B": 0.3}), block("2027-04-10", {"A": 0.9, "B": 0.1})])
    pending = scoring.score(led, {})
    assert pending["status"] == "pending" and pending["n_days"] == 2
    res = {"first_round": {"date": "2027-04-18", "shares": {}},
           "second_round": {"finalists": ["A", "B"], "winner": "A"}}
    final = scoring.score(led, res)
    assert final["status"] == "final"
    w = final["winner"]["model"]
    assert w["brier_mean"] == pytest.approx(((0.3 ** 2 * 2) + (0.1 ** 2 * 2)) / 2)
    assert w["brier_last"] == pytest.approx(0.02)
    assert final["winner"]["uniform_brier_mean"] == pytest.approx(0.5)
    assert final["winner"]["model"]["skill_vs_uniform"] == pytest.approx(1 - 0.1 / 0.5)
