#!/usr/bin/env python3

from __future__ import annotations

import os
import re

import numpy as np
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass


_DT_FORMATS_2 = (
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y-%m-%d %H:%M",
    "%d/%m/%Y %H:%M:%S",
)

_DT_FORMATS_1 = (
    "%Y/%m/%d-%H:%M:%S",
    "%Y-%m-%d-%H:%M:%S",
    "%Y/%m/%d-%H:%M",
    "%Y-%m-%d-%H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%dT%H:%M:%S",
    "%Y%m%d-%H%M%S",
    "%y%m%d-%H%M%S",
    "%Y-%m-%d_%H-%M-%S",
    "%Y%m%d_%H%M%S",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y%m%d",
)

EPOCH_THRESHOLD = 1e8


def _from_datetime():
    from datetime import datetime
    return datetime


def parse_time_tokens(tokens):
    s = None
    if len(tokens) >= 2:
        joined = tokens[0] + " " + tokens[1]
        for fmt in _DT_FORMATS_2:
            try:
                s = _from_datetime().strptime(joined, fmt)
                return s.timestamp(), 2, joined
            except ValueError:
                pass
    if tokens:
        for fmt in _DT_FORMATS_1:
            try:
                s = _from_datetime().strptime(tokens[0], fmt)
                return s.timestamp(), 1, tokens[0]
            except ValueError:
                pass
        try:
            value = float(tokens[0])
        except ValueError:
            return None, 0, None
        return value, 1, tokens[0]
    return None, 0, None


def _iter_rows(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            yield line.split()


_AUX_MAP = (("temperature", "temp"), ("pressure", "pres"),
            ("magnet", "mag"), ("magnetic", "mag"))


def friendly_aux(name):
    n = str(name).strip()
    for full, short in _AUX_MAP:
        m = re.match(r"(?i)^%s[n_]?[ _-]*(\d+)$" % full, n)
        if m:
            return "%s%s" % (short, m.group(1))
    return n


def read_aux_names(path, width):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if not s.startswith("#"):
                    break
                f = s.lstrip("#").strip().split()
                low = [x.lower() for x in f]
                if len(low) >= 5 and low[1] == "i_sig" and low[2] == "tide":
                    names = f[4:]
                    if len(names) >= width:
                        return [friendly_aux(x) for x in names[:width]]
    except OSError:
        pass
    return None


def load_dataset(path):
    t_list, t_abs, isig, tide, iref = [], [], [], [], []
    aux_rows = []

    for tokens in _iter_rows(path):
        if len(tokens) < 4:
            continue
        value, used, text = parse_time_tokens(tokens)
        if used == 0:
            continue
        try:
            rest = [float(x) for x in tokens[used:]]
        except ValueError:
            continue
        if len(rest) < 3:
            continue
        t_list.append(value)
        t_abs.append(text)
        isig.append(rest[0])
        tide.append(rest[1])
        iref.append(rest[2])
        aux_rows.append(rest[3:])

    if not t_list:
        raise SystemExit("[dataloader] 没有从 %s 读到任何数据行" % path)

    width = max(len(r) for r in aux_rows)
    aux = np.full((len(aux_rows), width), np.nan)
    for i, row in enumerate(aux_rows):
        aux[i, :len(row)] = row

    t = np.asarray(t_list, dtype=float)
    order = np.argsort(t, kind="stable")
    if not np.all(order == np.arange(t.size)):
        t = t[order]
        t_abs = [t_abs[i] for i in order]
        isig = list(np.asarray(isig)[order])
        tide = list(np.asarray(tide)[order])
        iref = list(np.asarray(iref)[order])
        aux = aux[order]

    tide_arr = np.asarray(tide, dtype=float)
    absolute = bool(t.size and np.nanmax(np.abs(t)) > EPOCH_THRESHOLD)
    finite = np.isfinite(tide_arr)
    tide_ok = bool(finite.any() and np.any(tide_arr[finite] != 0.0))

    return dict(
        path=path,
        n=t.size,
        t=t,
        t_abs=t_abs if absolute else None,
        absolute=absolute,
        isig=np.asarray(isig, dtype=float),
        tide=tide_arr,
        iref=np.asarray(iref, dtype=float),
        aux=aux,
        aux_names=(read_aux_names(path, width)
                   or ["col%d" % (5 + j) for j in range(width)]),
        tide_ok=tide_ok,
        tide_filled=int(finite.sum()),
    )


def fmt_epoch(values, fmt="%Y/%m/%d %H:%M:%S"):
    from datetime import datetime
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return []
    finite = np.isfinite(arr)
    if not finite.any() or np.nanmax(np.abs(arr[finite])) < EPOCH_THRESHOLD:
        return ["%.3f" % v for v in arr]
    return [datetime.fromtimestamp(v).strftime(fmt) for v in arr]


def interval_tag(path):
    m = re.search(r"_(\d+)s(?:_[A-Za-z0-9]+)*\.txt$",
                  os.path.basename(str(path)))
    return "%ss" % m.group(1) if m else ""


def tagged(out_dir, base, tag, ext):
    name = "%s_%s.%s" % (base, tag, ext) if tag else "%s.%s" % (base, ext)
    return os.path.join(out_dir, name)


def nan_mask(ds):
    bad = ~np.isfinite(ds["t"])
    bad |= ~np.isfinite(ds["isig"])
    bad |= ~np.isfinite(ds["tide"])
    bad |= ~np.isfinite(ds["iref"])
    if ds["aux"].size:
        bad |= ~np.isfinite(ds["aux"]).all(axis=1)
    return bad


def subset(ds, mask):
    out = dict(ds)
    out["n"] = int(np.count_nonzero(mask))
    out["t"] = ds["t"][mask]
    out["isig"] = ds["isig"][mask]
    out["tide"] = ds["tide"][mask]
    out["iref"] = ds["iref"][mask]
    out["aux"] = ds["aux"][mask]
    if ds["t_abs"] is not None:
        out["t_abs"] = [x for x, keep in zip(ds["t_abs"], mask) if keep]
    return out


def describe(ds):
    span = (ds["t"][-1] - ds["t"][0]) if ds["n"] > 1 else 0.0
    return ("%s: %d 点, 跨度 %.3f 天, tide %d/%d %s"
            % (ds["path"], ds["n"], span / 86400.0,
               ds.get("tide_filled", 0), ds["n"],
               "已填" if ds["tide_ok"] else "空缺"))


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        d = load_dataset(p)
        print(describe(d))
        print("  首行:", d["t_abs"][0] if d["t_abs"] else d["t"][0])
        print("  末行:", d["t_abs"][-1] if d["t_abs"] else d["t"][-1])
