"""Command line: `fe27 collect | model | backtest | all`."""
from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fe27", description="French presidential election 2027 forecast")
    ap.add_argument("command", choices=["collect", "model", "backtest", "score", "verify-ledger", "all"])
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--no-backfill", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from . import backtest, pipeline
    if args.command in ("model", "all") and pipeline.in_blackout():
        print("Période de réserve électorale (loi n° 77-808, art. 11) : pas de nouvelle publication.")
        if args.command == "model":
            return 0
    if args.command in ("collect", "all"):
        print(json.dumps(pipeline.collect(), indent=1))
    if args.command == "backtest":
        print(json.dumps(backtest.run(), indent=1, default=str))
        print(json.dumps(backtest.winprob(), indent=1, default=str))
    if args.command == "score":
        from . import scoring
        out = scoring.write()
        print(json.dumps({k: v for k, v in out.items() if k not in ("winner", "qualify")}, indent=1, default=str))
    if args.command == "verify-ledger":
        from . import ledger
        n = ledger.verify(str(pipeline.today()))
        print(f"ledger OK: {n} past rows unchanged")
    if args.command in ("model", "all") and not pipeline.in_blackout():
        st = pipeline.model(n_sims=args.sims, backfill=not args.no_backfill)
        res = st["sim"]
        top = sorted(res.p_win.items(), key=lambda x: -x[1])[:8]
        print("as of", res.asof, "| P(win):", ", ".join(f"{c} {p:.1%}" for c, p in top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
