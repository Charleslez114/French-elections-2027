"""Append-only journal of the forecasts actually published each day.

`data/forecasts/ledger.csv` is the record against which the model will be
judged after the vote. Rules:

* one block of rows per publication day (date, candidate);
* a run may only add today's block, or replace today's block if the
  pipeline runs again the same day; rows of earlier days are never
  rewritten (`append` enforces it, and `verify` checks it against the last
  commit in CI, so a past forecast cannot be quietly "improved");
* each block records when it was published and with which version of the
  code, so model changes are visible when scoring.

Because the file lives in git and is committed by the daily workflow,
every day's forecast is also timestamped by the commit history.
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess

import pandas as pd

from . import config

PATH = config.FORECASTS / "ledger.csv"
COLUMNS = [
    "date", "published_at", "model_version", "candidate", "p_run",
    "p_win_model", "p_win_market", "p_win_combined",
    "p_qualify_model", "p_qualify_market", "p_qualify_combined",
    "p_first_model", "share_q10", "share_q50", "share_q90",
]


class LedgerViolation(RuntimeError):
    pass


def model_version() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "local"


def load(path=PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"date": str, "model_version": str})


def rows_from_history(rows: list[dict]) -> pd.DataFrame:
    """Convert pipeline forecast rows (history format) into ledger rows."""
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for r in rows:
        out.append({
            "date": str(r["date"]), "published_at": now, "model_version": model_version(),
            "candidate": r["candidate"], "p_run": r.get("p_run"),
            "p_win_model": r.get("p_win"), "p_win_market": r.get("p_win_market"),
            "p_win_combined": r.get("p_win_ensemble"),
            "p_qualify_model": r.get("p_qualify"), "p_qualify_market": r.get("p_qualify_market"),
            "p_qualify_combined": r.get("p_qualify_ensemble"),
            "p_first_model": r.get("p_first"),
            "share_q10": r.get("share_q10"), "share_q50": r.get("share_q50"), "share_q90": r.get("share_q90"),
        })
    return pd.DataFrame(out, columns=COLUMNS)


def append(new: pd.DataFrame, path=PATH) -> pd.DataFrame:
    """Add (or replace) the block of the day in `new`; never touch older days."""
    days = set(new.date.astype(str))
    if len(days) != 1:
        raise LedgerViolation(f"a publication covers exactly one day, got {sorted(days)}")
    day = days.pop()
    old = load(path)
    if not old.empty and str(old.date.max()) > day:
        raise LedgerViolation(f"cannot publish {day}: the ledger already has {old.date.max()}")
    kept = old[old.date.astype(str) != day]
    out = pd.concat([kept, new[COLUMNS]], ignore_index=True) if not kept.empty else new[COLUMNS]
    out = out.sort_values(["date", "candidate"]).reset_index(drop=True)
    out.to_csv(path, index=False, float_format="%.6g")
    return out


def verify(today: str, path=PATH, ref: str = "HEAD") -> int:
    """Check, against the committed version, that only `today` changed.

    Returns the number of past rows checked. Raises LedgerViolation."""
    try:
        committed = subprocess.check_output(["git", "show", f"{ref}:{path.relative_to(config.ROOT)}"],
                                            cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True)
    except subprocess.CalledProcessError:
        return 0  # first publication
    from io import StringIO
    before = pd.read_csv(StringIO(committed), dtype={"date": str, "model_version": str})
    after = load(path)
    key = ["date", "candidate"]
    b = before[before.date < today].set_index(key).sort_index()
    a = after[after.date < today].set_index(key).sort_index()
    if not b.index.equals(a.index):
        missing = b.index.difference(a.index)
        added = a.index.difference(b.index)
        raise LedgerViolation(f"past rows removed {list(missing)[:5]} or added {list(added)[:5]}")
    diff = (b.fillna("∅").astype(str) != a.fillna("∅").astype(str)).any(axis=1)
    if diff.any():
        raise LedgerViolation(f"past forecasts modified: {list(b.index[diff])[:5]}")
    return len(b)
