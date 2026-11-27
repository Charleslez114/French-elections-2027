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

_session: requests.Session | None = None
_last_call: dict[str, float] = {}


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=2.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST"),
            respect_retry_after_header=True,
        )
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8"})
        _session = s
    return _session


def throttle(key: str, min_interval: float) -> None:
    """Wait so that two calls sharing `key` are at least `min_interval` s apart."""
    last = _last_call.get(key)
    if last is not None:
        wait = min_interval - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
    _last_call[key] = time.monotonic()


def get(url: str, *, params: dict | None = None, timeout: float = 30, throttle_key: str | None = None,
        min_interval: float = 0.0, headers: dict | None = None) -> requests.Response:
    if throttle_key:
        throttle(throttle_key, min_interval)
    r = session().get(url, params=params, timeout=timeout, headers=headers)
    r.raise_for_status()
    return r


def get_json(url: str, **kw: Any) -> Any:
    return get(url, **kw).json()
