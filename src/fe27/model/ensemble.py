"""Combination of the model with prediction markets.

Equal-weight logarithmic pooling: logit(p) = w logit(p_model) + (1 - w)
logit(p_market), renormalised over candidates. Equal weights are the
default because, without a track record for this election, they are hard
to beat (the "forecast combination puzzle", Stock & Watson 2004; Clemen
1989). Markets bring information polls lack (candidacy talks, legal
calendar, insiders' reading of the campaign); the model brings discipline
(no favourite-longshot bias, no thin-market noise, explicit uncertainty).
"""
from __future__ import annotations

import numpy as np

W_MODEL = 0.5
FLOOR = 0.001


def _logit(p):
    p = np.clip(p, FLOOR, 1 - FLOOR)
    return np.log(p / (1 - p))


def pool(model: dict[str, float], market: dict[str, float], w: float = W_MODEL,
         total: float = 1.0) -> dict[str, float]:
    """Pooled probabilities; candidates absent from the market keep the model value."""
    names = sorted(set(model) | set(market))
    raw = {}
    for c in names:
        pm, pk = model.get(c), market.get(c)
        if pm is None:
            # candidate priced by the market but not modelled (no polls): keep market,
            # but cap: it cannot be polled, so it cannot be compared
            raw[c] = pk
        elif pk is None:
            raw[c] = pm
        else:
            raw[c] = float(1 / (1 + np.exp(-(w * _logit(pm) + (1 - w) * _logit(pk)))))
    s = sum(raw.values())
    if s <= 0:
        return raw
    return {c: total * v / s for c, v in raw.items()}
