#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataloader import load_dataset, parse_time_tokens

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

try:
    import pipeline_config as _pc
    _DEFAULT_TIDE_DIR = _pc.TIDE_DIR
except Exception:
    _DEFAULT_TIDE_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "Theory_tide")
try:
    _DEFAULT_DATA_DIR = _pc.DATA_DIR
except NameError:
    _DEFAULT_DATA_DIR = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "data"))

_TIDE_NAME_RE = re.compile(
    r"^(?P<station>.+?)_(?P<interval>\d+)s_"
    r"(?P<Y>\d{4})_(?P<m>\d{2})_(?P<d>\d{2})_"
    r"(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})_(?P<hours>\d+)$")


def parse_tide_name(path):
    from datetime import datetime
    stem = os.path.splitext(os.path.basename(path))[0]
    m = _TIDE_NAME_RE.match(stem)
    if not m:
        return None
    g = m.groupdict()
    try:
        start = datetime(int(g["Y"]), int(g["m"]), int(g["d"]),
                         int(g["H"]), int(g["M"]), int(g["S"])).timestamp()
    except ValueError:
        return None
    return dict(path=path, station=g["station"], interval=int(g["interval"]),
                start=start, hours=float(g["hours"]))


def discover_tide_files(tide_dir):
    if not os.path.isdir(tide_dir):
        return []
    found = []
    for name in sorted(os.listdir(tide_dir)):
        if not name.lower().endswith((".csv", ".txt")):
            continue
        path = os.path.join(tide_dir, name)
        info = parse_tide_name(path) or dict(path=path, station=None,
                                             interval=None, start=None,
                                             hours=None)
        found.append(info)
    found.sort(key=lambda d: (d["start"] if d["start"] is not None else 0.0,
                              d["path"]))
    return found


def series_for_interval(files, interval=None):
    picked, tt, vv = [], [], []
    for info in files:
        if interval is not None and info.get("interval") not in (None, interval):
            continue
        try:
            t, v = read_tide_file(info["path"])
        except SystemExit:
            continue
        picked.append(os.path.basename(info["path"]))
        tt.append(t)
        vv.append(v)
    if not tt:
        return None, []
    t = np.concatenate(tt)
    v = np.concatenate(vv)
    order = np.argsort(t)
    t, v = t[order], v[order]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    return (t[keep], v[keep]), picked


def interval_of_data_file(path):
    m = re.search(r"_(\d+)s\.txt$", os.path.basename(path))
    return int(m.group(1)) if m else None


def auto_fill(data_paths, tide_dir=None, verbose=True):
    tide_dir = tide_dir or _DEFAULT_TIDE_DIR
    files = discover_tide_files(tide_dir)
    result = {}
    if verbose:
        print("\n" + "-" * 72)
        print("自动填 tide：%s" % tide_dir)
        if not files:
            print("  目录不存在或里面没有 csv/txt，跳过")
        for info in files:
            print("  发现 %-46s 间隔 %s  起点 %s  时长 %s h"
                  % (os.path.basename(info["path"]),
                     ("%gs" % info["interval"]) if info["interval"] else "?",
                     _stamp(info["start"]) if info["start"] else "?",
                     info["hours"] if info["hours"] else "?"))
    if not files:
        return {p: (0, 0) for p in data_paths}

    for path in data_paths:
        if not os.path.exists(path):
            continue
        want = interval_of_data_file(path)
        series, picked = series_for_interval(files, want)
        if series is None:
            series, picked = series_for_interval(files, None)
        if series is None:
            result[path] = (0, 0)
            continue
        t_src, v_src = series
        ds = load_dataset(path)
        filled, outside = fill_one(path, t_src, v_src)
        result[path] = (filled, ds["n"])
        if verbose:
            cover = ("完整" if outside == 0 else "有 %d 行落在潮汐时间范围外"
                     % outside)
            print("  %-20s 用 %s（%d 点）填了 %d/%d 行，%s"
                  % (os.path.basename(path), ", ".join(picked) or "?",
                     t_src.size, filled, ds["n"], cover))
    if verbose:
        print("-" * 72)
    return result


def _stamp(epoch):
    from datetime import datetime
    return datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M:%S")


def read_tide_file(path):
    times, values = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            parts = text.replace(",", " ").split()
            if len(parts) < 2:
                continue
            when, used, _ = parse_time_tokens(parts)
            if used == 0 or len(parts) < used + 1:
                continue
            try:
                value = float(parts[used])
            except ValueError:
                continue
            times.append(when)
            values.append(value)
    if not times:
        raise SystemExit("[fill_tide] 没有从 %s 读到潮汐数据" % path)
    order = np.argsort(times)
    return np.asarray(times)[order], np.asarray(values)[order]


def relative_to_absolute(t_rel, anchor):
    return np.asarray(t_rel, dtype=float) + anchor


def fill_one(data_path, t_src, v_src, backup=True):
    ds = load_dataset(data_path)
    anchor = ds["t"][0] if ds["n"] else 0.0

    t_src = np.asarray(t_src, dtype=float)
    if v_src.size and t_src.max() < anchor:
        t_src = relative_to_absolute(t_src, anchor)

    new_tide = np.interp(ds["t"], t_src, v_src,
                         left=np.nan, right=np.nan)
    outside = int(np.count_nonzero(~np.isfinite(new_tide)))
    keep = ~np.isfinite(new_tide)
    new_tide[keep] = ds["tide"][keep]

    with open(data_path, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()

    filled = 0
    row = 0
    out = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out.append(line)
            continue
        parts = stripped.split()
        _, used, _ = parse_time_tokens(parts)
        if used == 0 or len(parts) < used + 3:
            out.append(line)
            continue
        if row >= ds["n"]:
            out.append(line)
            continue
        value = new_tide[row]
        row += 1
        if not np.isfinite(value):
            out.append(line)
            continue
        parts[used + 1] = "%.9g" % value
        filled += 1
        out.append("\t".join(parts) + "\n")

    if backup:
        backup_path = data_path + ".bak"
        if not os.path.exists(backup_path):
            with open(data_path, "r", encoding="utf-8",
                      errors="replace") as src, \
                 open(backup_path, "w", encoding="utf-8") as dst:
                dst.write(src.read())

    with open(data_path, "w", encoding="utf-8") as handle:
        handle.writelines(out)
    return filled, outside


def main(argv=None):
    ap = argparse.ArgumentParser(description="把潮汐填进 data_*.txt 的 tide 列")
    ap.add_argument("--tide", default=None, help="潮汐文件（时间 + nm/s^2）")
    ap.add_argument("--tide-dir", default=None,
                    help="理论潮汐目录（默认 pipeline_config.TIDE_DIR，"
                         "即 Theory_tide/），配合 --auto 使用")
    ap.add_argument("--auto", action="store_true",
                    help="从 --tide-dir 里按文件名自动挑匹配间隔的潮汐文件")
    ap.add_argument("--tide-from-100s", action="store_true",
                    help="用 data_100s.txt 的 tide 插值填别的间隔")
    ap.add_argument("--data", nargs="*", default=None, help="要填的 data_*.txt")
    ap.add_argument("--data-dir", default=None,
                    help="data 所在目录（配合 --all）")
    ap.add_argument("--all", action="store_true",
                    help="填 data-dir 下所有 data_<间隔>s.txt")
    ap.add_argument("--no-backup", action="store_true",
                    help="不生成 .bak 备份")
    a = ap.parse_args(argv)

    if a.all:
        import glob
        directory = a.data_dir or _DEFAULT_DATA_DIR
        targets = sorted(glob.glob(os.path.join(directory, "data_*s.txt")))
    else:
        targets = list(a.data or [])
    if not targets:
        sys.exit("没有指定要填的 data 文件（--data 或 --all）")

    if a.auto or (a.tide is None and not a.tide_from_100s):
        tide_dir = a.tide_dir or _DEFAULT_TIDE_DIR
        stats = auto_fill(targets, tide_dir)
        bad = [p for p, (f, n) in stats.items() if f == 0]
        if bad:
            print("\n[注意] 以下文件没有填上 tide：")
            for p in bad:
                print("  %s" % p)
            print("  请检查 %s 里有没有覆盖这段时间的理论潮汐文件，"
                  "或改用 --tide 手工指定。" % tide_dir)
            return 1
        return 0

    if a.tide_from_100s:
        base = a.data_dir or _DEFAULT_DATA_DIR
        src_path = os.path.join(base, "data_100s.txt")
        ds = load_dataset(src_path)
        ok = np.isfinite(ds["tide"])
        if not ok.any():
            sys.exit("%s 的 tide 列还是空的，没办法用它插值" % src_path)
        t_src, v_src = ds["t"][ok], ds["tide"][ok]
        print("潮汐来源 : %s（%d 个有效点）" % (src_path, ok.sum()))
    else:
        if not a.tide:
            sys.exit("请给 --tide 潮汐文件，或加 --tide-from-100s")
        t_src, v_src = read_tide_file(a.tide)
        print("潮汐来源 : %s（%d 个点）" % (a.tide, t_src.size))

    for path in targets:
        if not os.path.exists(path):
            print("跳过（不存在）: %s" % path)
            continue
        filled, outside = fill_one(path, t_src, v_src,
                                   backup=not a.no_backup)
        ds = load_dataset(path)
        left = int(np.count_nonzero(~np.isfinite(ds["tide"])))
        print("%-24s 填了 %d 行，插值范围外 %d 行，仍为 nan %d 行%s"
              % (os.path.basename(path), filled, outside, left,
                 "（原文件已备份为 .bak）" if not a.no_backup else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
