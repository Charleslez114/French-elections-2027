"""Alternative data: attention and tone around each candidate.

Every collector is optional and fails soft: a source that is down, rate
limited or missing its (free) API key is skipped and logged, the rest of
the pipeline goes on.

| source            | metric                      | key            |
|-------------------|-----------------------------|----------------|
| Wikipedia (fr)    | daily page views            | none           |
| GDELT DOC 2.0     | French-language articles, average tone | none |
| Google News RSS   | articles in the last 24 h   | none           |
| Google Trends     | search interest (pytrends, or SerpAPI) | SERPAPI_KEY (optional) |
| YouTube Data v3   | videos published / views    | YOUTUBE_API_KEY |
| Bluesky           | posts / likes mentioning    | none, or BSKY_HANDLE + BSKY_APP_PASSWORD |
| Reddit            | posts / comments (r/france…)| REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET |

Output: data/raw/altdata_daily.csv  (date, candidate, source, metric, value)
"""
from __future__ import annotations

import datetime as dt
import logging
import urllib.parse

import feedparser
import pandas as pd

from .. import config
from ..http import Breaker, get, get_json, session, throttle

log = logging.getLogger("fe27.altdata")
OUT = config.RAW / "altdata_daily.csv"
COLS = ["date", "candidate", "source", "metric", "value"]


def tracked(polls_fr: pd.DataFrame | None = None, days: int = 60, top: int = 16) -> list[str]:
    """Candidates worth tracking: recently polled, ordered by average share."""
    reg = config.registry()
    if polls_fr is not None and not polls_fr.empty:
        recent = polls_fr[polls_fr.end_date >= polls_fr.end_date.max() - dt.timedelta(days=days)]
        names = recent.groupby("candidate").share.mean().sort_values(ascending=False).index.tolist()[:top]
    else:
        names = [c.name for c in config.candidates()]
    # always include the RN alternative
    for c in config.candidates():
        if c.group and c.name not in names:
            names.append(c.name)
    return [n for n in names if reg.get(n).known or len(n.split()) > 1]


# ---------------------------------------------------------------- Wikipedia

def wikipedia(cands: list[str], start: dt.date, end: dt.date) -> list[dict]:
    reg = config.registry()
    rows = []
    br = Breaker("wikipedia", budget=240)
    for c in cands:
        if br.open:
            break
        art = reg.get(c).wiki_fr or c.replace(" ", "_")
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/fr.wikipedia.org/"
               f"all-access/user/{urllib.parse.quote(art, safe='')}/daily/{start:%Y%m%d}00/{end:%Y%m%d}00")
        try:
            data = get_json(url, throttle_key="wiki", min_interval=0.1, patient=False)
            br.ok()
        except Exception as exc:
            br.fail(exc)
            continue
        for it in data.get("items", []):
            d = dt.datetime.strptime(it["timestamp"][:8], "%Y%m%d").date()
            rows.append({"date": d, "candidate": c, "source": "wikipedia", "metric": "views", "value": it["views"]})
    return rows


# ---------------------------------------------------------------- GDELT

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"


def gdelt(cands: list[str], days: int = 85) -> list[dict]:
    end = dt.datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    start = end - dt.timedelta(days=days)
    rows = []
    br = Breaker("gdelt", limit=3, budget=360)
    for c in cands[:12]:
        for mode, metric in (("timelinevolraw", "articles"), ("timelinetone", "tone")):
            if br.open:
                return rows
            params = {"query": f'"{c}" sourcelang:french', "mode": mode, "format": "json",
                      "startdatetime": start.strftime("%Y%m%d%H%M%S"),
                      "enddatetime": end.strftime("%Y%m%d%H%M%S")}
            try:
                r = get(GDELT, params=params, throttle_key="gdelt", min_interval=6.0, timeout=40, patient=False)
                if not r.text.strip().startswith("{"):
                    raise RuntimeError(r.text.strip()[:120])
                data = r.json()
                br.ok()
            except Exception as exc:
                br.fail(exc)
                continue
            for series in data.get("timeline", []):
                for pt in series.get("data", []):
                    d = dt.datetime.strptime(pt["date"][:8], "%Y%m%d").date()
                    rows.append({"date": d, "candidate": c, "source": "gdelt", "metric": metric,
                                 "value": float(pt["value"])})
                    if metric == "articles" and pt.get("norm"):
                        rows.append({"date": d, "candidate": c, "source": "gdelt", "metric": "articles_share",
                                     "value": float(pt["value"]) / float(pt["norm"]) * 1e4})
    return rows


# ---------------------------------------------------------------- Google News

def google_news(cands: list[str], today: dt.date) -> list[dict]:
    rows = []
    br = Breaker("google_news", budget=180)
    for c in cands:
        if br.open:
            break
        url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(f'"{c}" when:1d')
               + "&hl=fr&gl=FR&ceid=FR:fr")
        try:
            throttle("gnews", 1.0)
            resp = session(False).get(url, timeout=30)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            br.ok()
        except Exception as exc:
            br.fail(exc)
            continue
        n = len(feed.entries)
        outlets = len({e.get("source", {}).get("title", "") for e in feed.entries})
        rows.append({"date": today, "candidate": c, "source": "google_news", "metric": "articles", "value": n})
        rows.append({"date": today, "candidate": c, "source": "google_news", "metric": "outlets", "value": outlets})
    return rows


# ---------------------------------------------------------------- Google Trends

def google_trends(cands: list[str]) -> list[dict]:
    """Search interest, chained across groups of 5 with a common anchor."""
    if len(cands) < 2:
        return []
    anchor, others = cands[0], cands[1:13]
    groups = [[anchor] + others[i:i + 4] for i in range(0, len(others), 4)]
    key = config.env("SERPAPI_KEY")
    rows = []
    br = Breaker("google_trends", limit=1, budget=180)
    for g in groups:
        if br.open:
            break
        try:
            df = _trends_serpapi(g, key) if key else _trends_pytrends(g)
            br.ok()
        except Exception as exc:
            br.fail(exc)
            continue
        if df is None or df.empty or anchor not in df:
            continue
        scale = 100.0 / max(df[anchor].max(), 1e-9)
        for c in g:
            if c == anchor and g is not groups[0]:
                continue
            for d, v in df[c].items():
                rows.append({"date": d, "candidate": c, "source": "google_trends", "metric": "interest",
                             "value": float(v) * scale})
    return rows


def _trends_pytrends(group):
    from pytrends.request import TrendReq  # optional dependency
    py = TrendReq(hl="fr-FR", tz=-60, timeout=(10, 25), retries=0)
    py.build_payload(group, timeframe="today 3-m", geo="FR")
    df = py.interest_over_time()
    if df.empty:
        return df
    df.index = df.index.date
    return df[group]


def _trends_serpapi(group, key):
    data = get_json("https://serpapi.com/search.json", params={
        "engine": "google_trends", "q": ",".join(group), "geo": "FR", "date": "today 3-m",
        "data_type": "TIMESERIES", "api_key": key}, timeout=60, patient=False)
    recs = {}
    for pt in data.get("interest_over_time", {}).get("timeline_data", []):
        d = dt.datetime.utcfromtimestamp(int(pt["timestamp"])).date()
        for v in pt.get("values", []):
            recs.setdefault(d, {})[v["query"]] = float(v.get("extracted_value", 0))
    return pd.DataFrame.from_dict(recs, orient="index").sort_index()


# ---------------------------------------------------------------- YouTube

def youtube(cands: list[str], today: dt.date) -> list[dict]:
    key = config.env("YOUTUBE_API_KEY")
    if not key:
        log.info("youtube: no YOUTUBE_API_KEY, skipped")
        return []
    since = (dt.datetime.combine(today, dt.time()) - dt.timedelta(days=1)).isoformat() + "Z"
    rows = []
    br = Breaker("youtube", budget=240)
    for c in cands:
        if br.open:
            break
        try:
            s = get_json("https://www.googleapis.com/youtube/v3/search", patient=False, params={
                "part": "id", "q": f'"{c}"', "type": "video", "publishedAfter": since, "maxResults": 50,
                "regionCode": "FR", "relevanceLanguage": "fr", "key": key})
            ids = [it["id"]["videoId"] for it in s.get("items", []) if it.get("id", {}).get("videoId")]
            views = 0
            if ids:
                v = get_json("https://www.googleapis.com/youtube/v3/videos", patient=False, params={
                    "part": "statistics", "id": ",".join(ids), "key": key})
                views = sum(int(it.get("statistics", {}).get("viewCount", 0)) for it in v.get("items", []))
            br.ok()
        except Exception as exc:
            br.fail(exc)
            continue
        rows.append({"date": today, "candidate": c, "source": "youtube", "metric": "videos", "value": len(ids)})
        rows.append({"date": today, "candidate": c, "source": "youtube", "metric": "views", "value": views})
    return rows


# ---------------------------------------------------------------- Bluesky

def _bsky_token() -> str | None:
    handle, pwd = config.env("BSKY_HANDLE"), config.env("BSKY_APP_PASSWORD")
    if not (handle and pwd):
        return None
    r = session(False).post("https://bsky.social/xrpc/com.atproto.server.createSession",
                       json={"identifier": handle, "password": pwd}, timeout=30)
    r.raise_for_status()
    return r.json()["accessJwt"]


def bluesky(cands: list[str], today: dt.date, max_pages: int = 5) -> list[dict]:
    since = (dt.datetime.combine(today, dt.time()) - dt.timedelta(days=1)).isoformat() + "Z"
    until = dt.datetime.combine(today, dt.time()).isoformat() + "Z"
    token = None
    base = "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts"
    rows = []
    br = Breaker("bluesky", budget=240)
    for c in cands:
        if br.open:
            break
        n = likes = 0
        cursor = None
        try:
            for _ in range(max_pages):
                params = {"q": f'"{c}"', "since": since, "until": until, "limit": 100, "lang": "fr"}
                if cursor:
                    params["cursor"] = cursor
                headers = {"Authorization": f"Bearer {token}"} if token else None
                url = "https://bsky.social/xrpc/app.bsky.feed.searchPosts" if token else base
                throttle("bsky", 0.5)
                r = session(False).get(url, params=params, headers=headers, timeout=30)
                if r.status_code in (401, 403) and token is None:
                    token = _bsky_token()
                    if token is None:
                        raise RuntimeError(f"HTTP {r.status_code}; set BSKY_HANDLE/BSKY_APP_PASSWORD")
                    continue
                r.raise_for_status()
                data = r.json()
                posts = data.get("posts", [])
                n += len(posts)
                likes += sum(int(p.get("likeCount", 0)) for p in posts)
                cursor = data.get("cursor")
                if not cursor or not posts:
                    break
            br.ok()
        except Exception as exc:
            br.fail(exc)
            if "BSKY_HANDLE" in str(exc):
                return rows
            continue
        rows.append({"date": today, "candidate": c, "source": "bluesky", "metric": "posts", "value": n})
        rows.append({"date": today, "candidate": c, "source": "bluesky", "metric": "likes", "value": likes})
    return rows


# ---------------------------------------------------------------- Reddit

SUBREDDITS = "france+AskFrance+actualite+FranceDigeste+francepolitique"


def reddit(cands: list[str], today: dt.date) -> list[dict]:
    cid, secret = config.env("REDDIT_CLIENT_ID"), config.env("REDDIT_CLIENT_SECRET")
    if not (cid and secret):
        log.info("reddit: no REDDIT_CLIENT_ID/SECRET, skipped")
        return []
    try:
        r = session(False).post("https://www.reddit.com/api/v1/access_token", auth=(cid, secret),
                           data={"grant_type": "client_credentials"}, timeout=30)
        r.raise_for_status()
        token = r.json()["access_token"]
    except Exception as exc:
        log.warning("reddit auth: %s", exc)
        return []
    rows = []
    br = Breaker("reddit", budget=180)
    for c in cands:
        if br.open:
            break
        try:
            throttle("reddit", 1.1)
            r = session(False).get(f"https://oauth.reddit.com/r/{SUBREDDITS}/search",
                              params={"q": f'"{c}"', "restrict_sr": 1, "sort": "new", "t": "day", "limit": 100},
                              headers={"Authorization": f"bearer {token}"}, timeout=30)
            r.raise_for_status()
            posts = [ch["data"] for ch in r.json().get("data", {}).get("children", [])]
            br.ok()
        except Exception as exc:
            br.fail(exc)
            continue
        rows.append({"date": today, "candidate": c, "source": "reddit", "metric": "posts", "value": len(posts)})
        rows.append({"date": today, "candidate": c, "source": "reddit", "metric": "comments",
                     "value": sum(int(p.get("num_comments", 0)) for p in posts)})
    return rows


# ---------------------------------------------------------------- orchestration

def collect(polls_fr: pd.DataFrame | None = None, today: dt.date | None = None,
            backfill_from: dt.date = dt.date(2025, 11, 1)) -> pd.DataFrame:
    today = today or dt.date.today()
    cands = tracked(polls_fr)
    old = load()
    wiki_start = backfill_from if old.empty or "wikipedia" not in set(old.source) else today - dt.timedelta(days=21)
    jobs = [
        ("wikipedia", lambda: wikipedia(cands, wiki_start, today - dt.timedelta(days=1))),
        ("gdelt", lambda: gdelt(cands)),
        ("google_news", lambda: google_news(cands, today)),
        ("google_trends", lambda: google_trends(cands)),
        ("youtube", lambda: youtube(cands, today)),
        ("bluesky", lambda: bluesky(cands, today)),
        ("reddit", lambda: reddit(cands, today)),
    ]
    new = []
    status = {}
    for name, fn in jobs:
        try:
            rows = fn()
        except Exception as exc:
            log.warning("%s failed: %s", name, exc)
            rows = []
        status[name] = len(rows)
        new.extend(rows)
        log.info("altdata: %s -> %d rows", name, len(rows))
    df = pd.DataFrame(new, columns=COLS)
    if not old.empty:
        df = pd.concat([old, df], ignore_index=True)
    # newest value wins (GDELT and Wikipedia re-send recent days)
    df = df.drop_duplicates(["date", "candidate", "source", "metric"], keep="last").sort_values(COLS[:4])
    df.to_csv(OUT, index=False)
    pd.Series(status, name="rows").to_csv(config.RAW / "altdata_status.csv")
    return df


def load() -> pd.DataFrame:
    if not OUT.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(OUT)
    df["date"] = pd.to_datetime(df.date).dt.date
    return df


# ---------------------------------------------------------------- economy

EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{ds}"
ECONOMY = {
    "unemployment": [("une_rt_m", {"geo": "FR", "s_adj": "SA", "age": "TOTAL", "sex": "T", "unit": "PC_ACT"})],
    # HICP moved to ECOICOP v2 in 2026 (prc_hicp_minr); the old table stops in late 2025
    "inflation": [("prc_hicp_manr", {"geo": "FR", "coicop": "CP00", "unit": "RCH_A"}),
                  ("prc_hicp_minr", {"geo": "FR", "coicop18": "TOTAL", "unit": "RCH_A"})],
    "consumer_confidence": [("ei_bsco_m", {"geo": "FR", "indic": "BS-CSMCI", "s_adj": "SA", "unit": "BAL"})],
}


def economy() -> pd.DataFrame:
    rows = {}
    for name, tables in ECONOMY.items():
        for ds, filt in tables:  # later tables override earlier ones
            try:
                data = get_json(EUROSTAT.format(ds=ds), params={**filt, "sinceTimePeriod": "2019-01"},
                                timeout=60, patient=False)
                times = data["dimension"]["time"]["category"]["index"]
                values = data["value"]
                for period, pos in times.items():
                    v = values.get(str(pos))
                    if v is not None:
                        rows[(dt.date.fromisoformat(period + "-01"), name)] = float(v)
            except Exception as exc:
                log.warning("eurostat %s/%s: %s", name, ds, exc)
    df = pd.DataFrame([{"date": d, "series": n, "value": v} for (d, n), v in sorted(rows.items())],
                      columns=["date", "series", "value"])
    if not df.empty:
        df.to_csv(config.RAW / "economy.csv", index=False)
    return df
