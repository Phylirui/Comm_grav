from __future__ import annotations

import csv
import html
import io
import math
import os
import re
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

import urllib.request
from collections import namedtuple
from datetime import datetime, timedelta, timezone

BJT = timezone(timedelta(hours=8))
UTC = timezone.utc

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
CENC_URL = "https://data.earthquake.cn/datashare/report.shtml?PAGEID=zxdzall"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124 Safari/537.36")


class Event(namedtuple("Event", "t lat lon depth mag place source")):
    __slots__ = ()

    def bjt(self):
        return datetime.fromtimestamp(self.t, BJT)


_DT_FMTS = ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M",
            "%Y-%m-%dT%H:%M:%S", "%Y/%m/%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%f")


def _epoch(s, fmt=None, tz=BJT):
    s = str(s).strip()
    if s.endswith("Z"):
        s = s[:-1]
    for f in ((fmt,) if fmt else _DT_FMTS):
        try:
            return datetime.strptime(s, f).replace(tzinfo=tz).timestamp()
        except ValueError:
            pass
    raise ValueError("认不出时间：%r" % s)


def to_bjt(ep):
    return datetime.fromtimestamp(ep, BJT)


def to_utc(ep):
    return datetime.fromtimestamp(ep, UTC)


def _get(url, timeout=90.0, referer=None):
    hdr = {"User-Agent": UA, "Accept": "*/*"}
    if referer:
        hdr["Referer"] = referer
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def gc_km(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    dl = math.radians(lo2 - lo1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.acos(max(-1.0, min(1.0, c)))) * 111.19


def fetch_usgs(start, end, min_mag=5.0, timeout=90.0, verbose=True):
    def iso(s):
        s = str(s).strip()
        if len(s) == 10:
            return s + "T00:00:00"
        return s.replace(" ", "T")
    url = ("%s?format=csv&starttime=%s&endtime=%s&minmagnitude=%s&orderby=time"
           % (USGS_URL, iso(start), iso(end), min_mag))
    if verbose:
        print("[usgs] %s" % url)
    raw = _get(url, timeout=timeout)
    out = []
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8", "replace"))):
        if r.get("type") not in (None, "", "earthquake"):
            continue
        try:
            t = _epoch(r["time"], tz=UTC)
            out.append(Event(t, float(r["latitude"]), float(r["longitude"]),
                             float(r["depth"]), float(r["mag"]),
                             r.get("place", ""), "USGS"))
        except (KeyError, ValueError):
            continue
    if verbose:
        print("[usgs] %d 条" % len(out))
    return out


_Q = r"""class=['"]cls-data-content-list['"]>(.*?)</div>"""

_TIME_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}")


def parse_cenc_row(v):
    ti = None
    for i, cell in enumerate(v):
        if _TIME_RE.match(cell):
            ti = i
            break
    if ti is None or ti + 4 >= len(v):
        return None
    try:
        t = _epoch(v[ti], tz=BJT)
        lon, lat = float(v[ti + 1]), float(v[ti + 2])
        dep, mag = float(v[ti + 3]), float(v[ti + 4])
    except ValueError:
        return None
    place = v[ti + 5] if ti + 5 < len(v) else ""
    return Event(t, lat, lon, dep, mag, place, "CENC")


def parse_cenc_html(raw):
    txt = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    out = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", txt, re.S):
        v = [re.sub(r"<[^>]+>", "", html.unescape(x)).strip()
             for x in re.findall(_Q, tr, re.S)]
        if len(v) < 6:
            continue
        e = parse_cenc_row(v)
        if e is not None:
            out.append(e)
    return out


def fetch_cenc(pagesize=2000, timeout=90.0, url=None, verbose=True):
    url = url or CENC_URL
    if pagesize and "catalog_PAGESIZE" not in url:
        url = "%s%scatalog_PAGESIZE=%d" % (url, "&" if "?" in url else "?", pagesize)
    if verbose:
        print("[cenc] %s" % url)
    raw = _get(url, timeout=timeout, referer=CENC_URL)
    out = parse_cenc_html(raw)
    if verbose:
        print("[cenc] %d 条" % len(out))
    return out


def dedupe(events, dt=120.0, dkm=300.0):
    def rank(e):
        return (e.mag is None, e.source != "USGS")
    out = []
    for e in sorted(events, key=lambda x: (x.t, rank(x))):
        for k, f in enumerate(out):
            if abs(f.t - e.t) <= dt and gc_km(f.lat, f.lon, e.lat, e.lon) <= dkm:
                if rank(e) < rank(f):
                    out[k] = e
                break
        else:
            out.append(e)
    return sorted(out, key=lambda x: x.t)


def save_csv(events, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["bjt", "utc", "mag", "lat", "lon", "depth_km",
                    "source", "place"])
        for e in events:
            w.writerow([to_bjt(e.t).strftime("%Y-%m-%d %H:%M:%S"),
                        to_utc(e.t).strftime("%Y-%m-%d %H:%M:%S"),
                        "" if e.mag is None else e.mag,
                        e.lat, e.lon, e.depth, e.source, e.place])
    return path


def load_csv(path):
    out = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = _epoch(r["utc"], tz=UTC)
                out.append(Event(t, float(r["lat"]), float(r["lon"]),
                                 float(r["depth_km"] or 0.0),
                                 float(r["mag"]) if r["mag"] else None,
                                 r.get("place", ""), r.get("source", "CSV")))
            except (KeyError, ValueError):
                continue
    return sorted(out, key=lambda x: x.t)


def load_catalog(start, end, min_mag=5.0, sources=("usgs", "cenc"),
                 cenc_pagesize=2000, verbose=True, usgs_kw=None,
                 cache=None, offline=False, refresh=False):
    def as_ep(s, default):
        if s is None:
            return default
        if isinstance(s, (int, float)):
            return float(s)
        s = str(s).strip()
        fmt = "%Y-%m-%d" if len(s) == 10 else "%Y-%m-%d %H:%M:%S"
        return datetime.strptime(s, fmt).replace(tzinfo=UTC).timestamp()
    lo, hi = as_ep(start, 0.0), as_ep(end, 4e9)

    if cache and os.path.exists(cache) and not refresh:
        try:
            ev = load_csv(cache)
            ev = [e for e in ev if lo <= e.t <= hi]
            if ev:
                if verbose:
                    print("[cache] 用 %s 里的 %d 条（--refresh 可强制重抓）"
                          % (cache, len(ev)))
                return ev
            if offline:
                return []
        except Exception as exc:
            print("[cache] 读 %s 失败：%s" % (cache, exc), file=sys.stderr)
    if offline:
        print("[离线] %s 不可用，且 --offline，返回空目录" % cache,
              file=sys.stderr)
        return []

    ev = []
    if "usgs" in sources:
        try:
            ev += fetch_usgs(start, end, min_mag, verbose=verbose,
                             **(usgs_kw or {}))
        except Exception as exc:
            print("[usgs] 失败：%s" % exc, file=sys.stderr)
    if "cenc" in sources:
        try:
            c = fetch_cenc(pagesize=cenc_pagesize, verbose=verbose)
            ev += [e for e in c if lo <= e.t <= hi]
        except Exception as exc:
            print("[cenc] 失败：%s" % exc, file=sys.stderr)
    ev = dedupe([e for e in ev if lo <= e.t <= hi])
    if cache and ev:
        save_csv(ev, cache)
        if verbose:
            print("[cache] 已存 %s（%d 条）" % (cache, len(ev)))
    return ev


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="抓 USGS + CENC 地震目录")
    ap.add_argument("start", help="UTC 起始，YYYY-MM-DD")
    ap.add_argument("end", help="UTC 结束，YYYY-MM-DD")
    ap.add_argument("--min-mag", type=float, default=5.0)
    ap.add_argument("--sources", default="usgs,cenc")
    ap.add_argument("--out", default=None, help="写成 CSV（时间为北京时间）")
    ap.add_argument("--cache", default=None,
                    help="本地缓存 CSV；存在就直接读，抓完自动写")
    ap.add_argument("--offline", action="store_true", help="完全不联网")
    ap.add_argument("--refresh", action="store_true", help="忽略缓存重新抓")
    ap.add_argument("--max", type=int, default=0, help="只打印前 N 条")
    a = ap.parse_args(argv)

    ev = load_catalog(a.start, a.end, a.min_mag,
                      sources=tuple(s.strip() for s in a.sources.split(",") if s.strip()),
                      cache=a.cache, offline=a.offline, refresh=a.refresh)
    print("\n共 %d 条" % len(ev))
    print("%-19s %-19s %5s %8s %8s %-6s %s"
          % ("北京时间", "UTC", "M", "lat", "lon", "src", "地点"))
    for e in ev[:a.max or None]:
        print("%-19s %-19s %5s %7.2f %7.2f %-6s %s"
              % (to_bjt(e.t).strftime("%Y-%m-%d %H:%M:%S"),
                 to_utc(e.t).strftime("%Y-%m-%d %H:%M:%S"),
                 ("%.1f" % e.mag) if e.mag is not None else "?", e.lat, e.lon,
                 e.source, e.place))
    if a.out:
        save_csv(ev, a.out)
        print("已写出 %s" % a.out)


if __name__ == "__main__":
    main()
