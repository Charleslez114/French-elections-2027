"""Shared HTTP session with retries, polite rate limiting and logging."""
from __future__ import annotations

import logging
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import USER_AGENT

log = logging.getLogger("fe27")

_sessions: dict[bool, requests.Session] = {}
_last_call: dict[str, float] = {}


def session(patient: bool = True) -> requests.Session:
    """patient=True retries 5xx/429 with back-off (core data); patient=False
    fails fast (optional alt-data sources, which must never stall the run)."""
    if patient not in _sessions:
        s = requests.Session()
        retry = Retry(
            total=4 if patient else 1,
            backoff_factor=2.0 if patient else 0.5,
            status_forcelist=(429, 500, 502, 503, 504) if patient else (500, 502, 503, 504),
            allowed_methods=("GET", "POST"),
            respect_retry_after_header=patient,
        )
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8"})
        _sessions[patient] = s
    return _sessions[patient]


class Breaker:
    """Stops querying a source after `limit` consecutive failures or once its
    time budget (seconds) is spent."""

    def __init__(self, name: str, limit: int = 3, budget: float = 300.0):
        self.name, self.limit, self.budget = name, limit, budget
        self.fails = 0
        self.t0 = time.monotonic()

    @property
    def open(self) -> bool:
        if self.fails >= self.limit:
            return True
        return time.monotonic() - self.t0 > self.budget

    def ok(self) -> None:
        self.fails = 0

    def fail(self, exc: Exception) -> None:
        self.fails += 1
        log.warning("%s: %s", self.name, exc)
        if self.fails == self.limit:
            log.warning("%s: %d failures in a row, source skipped for this run", self.name, self.limit)


def throttle(key: str, min_interval: float) -> None:
    """Wait so that two calls sharing `key` are at least `min_interval` s apart."""
    last = _last_call.get(key)
    if last is not None:
        wait = min_interval - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
    _last_call[key] = time.monotonic()


def get(url: str, *, params: dict | None = None, timeout: float = 30, throttle_key: str | None = None,
        min_interval: float = 0.0, headers: dict | None = None, patient: bool = True) -> requests.Response:
    if throttle_key:
        throttle(throttle_key, min_interval)
    r = session(patient).get(url, params=params, timeout=timeout, headers=headers)
    r.raise_for_status()
    return r


def get_json(url: str, **kw: Any) -> Any:
    return get(url, **kw).json()
