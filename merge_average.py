#!/usr/bin/env python3

import os
import sys
import glob
import argparse
import datetime as _dt

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataloader import parse_time_tokens

try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pipeline_config as _pc
    _DEFAULT_OUT_DIR = _pc.WORK_DIR
    _ANCHOR_DIR = _pc.WORK_DIR
    _DEFAULT_FOLDER_DIR = _pc.REGRESS_DIR
except Exception:
    _DEFAULT_OUT_DIR = os.getcwd()
    _ANCHOR_DIR = os.path.dirname(os.path.abspath(__file__))
    _DEFAULT_FOLDER_DIR = os.getcwd()

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

INTERVAL = 100.0
INTERVALS = [100.0, 10.0]

START_TIME = "auto"
ANCHOR_NAME = "laser_anchor.txt"

REPORT_NAME = "merge_report.txt"


SPIKE_THRESHOLD = 20
SPIKE_COL       = 2
SPIKE_BOTH_SIDES = True
SPIKE_FOLDERS   = "pressure"


def parse_file(path):
    try:
        mat = np.loadtxt(path, ndmin=2)
        if mat.size:
            return mat
    except Exception:
        pass

    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            toks = s.replace(",", " ").split()
            try:
                vals = [float(x) for x in toks]
            except ValueError:
                continue
            if len(vals) >= 2:
                rows.append(vals)
    if not rows:
        return None
    ncol = max(len(r) for r in rows)
    mat = np.zeros((len(rows), ncol))
    for i, r in enumerate(rows):
        mat[i, :len(r)] = r
    return mat


def drop_meta_cols(mat):
    keep = [0]
    dropped = []
    for j in range(1, mat.shape[1]):
        col = mat[:, j]
        nz = np.flatnonzero(col != 0)
        if len(nz) <= 2 and (len(nz) == 0 or nz[-1] < 3):
            dropped.append(j)
        else:
            keep.append(j)
    return mat[:, keep], dropped


def name_to_time(path, year):
    base = os.path.basename(path)
    mo = int(base[0:2])
    da = int(base[2:4])
    ho = int(base[5:7])
    mi = int(base[7:9])
    se = int(base[9:11])
    return _dt.datetime(year, mo, da, ho, mi, se).timestamp()


def parse_start_time(txt, year):
    if not txt:
        return None
    s = txt.strip()
    try:
        dt = _dt.datetime.strptime(s, "%m%d-%H%M%S")
    except ValueError:
        sys.exit("ERROR: START_TIME %r is not in the form mmdd-HHMMSS "
                 "(e.g. 1006-053740)" % (txt,))
    return dt.replace(year=year).timestamp()


def fmt_ts(epoch):
    return _dt.datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M:%S")


def compact_ts(epoch):
    dt = _dt.datetime.fromtimestamp(epoch)
    return "%02d%02d%02d-%02d%02d%02d" % (
        dt.year % 100, dt.month, dt.day,
        dt.hour, dt.minute, dt.second)


def fix_final_file(src_path, out_path):
    with open(src_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    header = []
    body = []
    for ln in lines:
        if ln.startswith("#") or not ln.strip():
            header.append(ln)
        else:
            body.append(ln)

    parts_list = []
    vals_list = []
    for ln in body:
        parts = ln.split()
        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except ValueError:
                vals.append(np.nan)
        parts_list.append(parts)
        vals_list.append(vals)

    if not parts_list:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.writelines(header)
        return 0

    ncol = min(len(p) for p in parts_list)
    if not (0 <= SPIKE_COL < ncol):
        print("warning: SPIKE_COL %d out of range for %s (max col %d); "
              "file copied unchanged"
              % (SPIKE_COL, os.path.basename(src_path), ncol - 1))
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.writelines(header)
            fh.writelines(body)
        return 0

    n = len(parts_list)
    fixed = 0
    for i in range(1, n - 1):
        a = vals_list[i - 1][SPIKE_COL]
        b = vals_list[i][SPIKE_COL]
        c = vals_list[i + 1][SPIKE_COL]
        if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
            continue
        if abs(b - a) <= SPIKE_THRESHOLD:
            continue
        if SPIKE_BOTH_SIDES and abs(c - b) <= SPIKE_THRESHOLD:
            continue
        new_val = 0.5 * (a + c)
        parts_list[i][SPIKE_COL] = "%.8g" % new_val
        vals_list[i][SPIKE_COL] = new_val
        fixed += 1

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.writelines(header)
        fh.write("# spike scan : col %d, threshold %g, both_sides %s, "
                 "fixed %d point(s)\n"
                 % (SPIKE_COL, SPIKE_THRESHOLD, SPIKE_BOTH_SIDES, fixed))
        for parts in parts_list:
            fh.write(" ".join(parts) + "\n")
    return fixed


def grid_average(rel, data, interval, nbins):
    idx = np.floor(rel / interval).astype(np.int64)
    inside = (idx >= 0) & (idx < nbins)
    idx = idx[inside]
    vals = data[inside]
    counts = np.bincount(idx, minlength=nbins).astype(float)
    out = np.full((nbins, data.shape[1]), np.nan)
    if idx.size:
        for j in range(data.shape[1]):
            s = np.bincount(idx, weights=vals[:, j], minlength=nbins)
            np.divide(s, counts, out=out[:, j], where=counts > 0)
    return out


def process_folder(folder, out_dir, year_override=None, intervals=None):
    if intervals is None:
        intervals = [INTERVAL]
    intervals = sorted(float(v) for v in intervals)
    fname = os.path.basename(os.path.normpath(folder))

    def skipped(reason):
        print("SKIP %-14s %s" % (fname, reason))
        return [{"folder": fname, "status": "skipped", "reason": reason,
                 "start": None, "end": None, "dropped": 0, "lead": 0,
                 "out": None, "interval": iv} for iv in intervals]

    files = sorted(glob.glob(os.path.join(folder, "*.txt")))
    if not files:
        return skipped("no *.txt files in folder")

    year = (year_override if year_override is not None
            else _dt.datetime.fromtimestamp(os.path.getmtime(files[0])).year)

    ncol_ref = None
    g_parts = []
    d_parts = []
    for fi, path in enumerate(files):
        mat = parse_file(path)
        if mat is None or mat.shape[0] < 2:
            print("warning: cannot read %s, skipped" % path)
            continue
        mat, dropped = drop_meta_cols(mat)
        if mat.shape[1] < 2:
            print("warning: %s has no data columns after cleanup, skipped"
                  % path)
            continue
        t = mat[:, 0]
        data = mat[:, 1:]
        if ncol_ref is None:
            ncol_ref = data.shape[1]
        elif data.shape[1] != ncol_ref:
            print("warning: %s has %d data cols, expected %d (padding)"
                  % (path, data.shape[1], ncol_ref))
            if data.shape[1] < ncol_ref:
                pad = np.zeros((data.shape[0], ncol_ref - data.shape[1]))
                data = np.hstack([data, pad])
            else:
                data = data[:, :ncol_ref]

        name_t = name_to_time(path, year)
        last_rel = float(t[-1])
        t_abs = name_t + t - last_rel
        g_parts.append(t_abs)
        d_parts.append(data)

    if not g_parts:
        return skipped("no usable data in folder")

    g = np.concatenate(g_parts)
    data = np.vstack(d_parts)
    order = np.argsort(g)
    g = g[order]
    data = data[order]

    mat0 = parse_file(files[0])
    D1 = float(mat0[-1, 0]) if mat0 is not None else float(g[0])
    start = name_to_time(files[0], year) - D1
    end = name_to_time(files[-1], year)
    t_first_actual = float(g[0])
    t_last_actual = float(g[-1])

    dropped = 0
    start_cfg = parse_start_time(START_TIME, year)
    if start_cfg is not None:
        keep = g >= start_cfg
        if not np.any(keep):
            return skipped("no data at/after START_TIME %s "
                           "(folder data spans %s .. %s)"
                           % (fmt_ts(start_cfg), fmt_ts(t_first_actual),
                              fmt_ts(t_last_actual)))
        dropped = int(g.size - int(keep.sum()))
        g = g[keep]
        data = data[keep]
        start = start_cfg
        t_first_actual = float(g[0])
        t_last_actual = float(g[-1])

    duration = end - start

    results = []

    for interval in intervals:
        nbins = int(np.ceil(duration / interval)) + 1
        out_t = np.arange(nbins) * interval
        out_d = grid_average(g - start, data, interval, nbins)

        has_data = np.isfinite(out_d).any(axis=1)
        lead = int(np.argmax(has_data)) if np.any(has_data) else nbins

        tag = "%ds" % int(round(interval))
        out_name = "%s_full_%s.txt" % (fname, tag)
        out_path = os.path.join(out_dir, out_name)

        hdr = [
            "# source folder : %s" % fname,
            "# merged files  : %d" % len(files),
            "# start         : %s  (epoch %.0f)" % (fmt_ts(start), start),
            "# end           : %s  (epoch %.0f)" % (fmt_ts(end), end),
            "# duration      : %.4f days (%.0f s)"
            % (duration / 86400.0, duration),
            "# interval      : %.0f s" % interval,
            "# start filter  : %s" % (START_TIME or "none"),
            "# clipped       : %d raw sample(s) dropped before grid start"
            % dropped,
            "# lead empty bins: %d (grid starts at START_TIME)" % lead,
            "# columns       : time_s, time_abs(%y%m%d-%H%M%S), " + ", ".join(
                "data%d" % (j + 1) for j in range(data.shape[1])),
            "# note          : NaN = no data in that %g s bin" % interval,
            "# verify        : first data point abs %.3f, last %.3f"
            % (t_first_actual, t_last_actual),
        ]

        with open(out_path, "w", encoding="utf-8") as fh:
            for line in hdr:
                fh.write("# %s\n" % line)
            for i in range(nbins):
                ts = compact_ts(start + out_t[i])
                row = ["%.8g" % out_t[i], ts]
                for j in range(out_d.shape[1]):
                    v = out_d[i, j]
                    row.append("nan" if np.isnan(v) else "%.8g" % v)
                fh.write(" ".join(row) + "\n")

        info = {"folder": fname, "status": "ok", "reason": "",
                "start": start, "end": end, "dropped": dropped, "lead": lead,
                "out": out_name, "interval": interval}

        print("=" * 60)
        print("folder     : %s" % folder)
        print("files      : %d" % len(files))
        print("interval   : %g s" % interval)
        print("start      : %s" % fmt_ts(start))
        print("end        : %s" % fmt_ts(end))
        print("duration   : %.4f days (%.0f s)"
              % (duration / 86400.0, duration))
        print("filter     : %s" % (START_TIME or "none"))
        print("clipped    : %d raw sample(s) dropped before grid start"
              % dropped)
        print("grid lead  : %d empty bin(s) before first data point" % lead)
        print("verify     : first point abs %s, last point abs %s"
              % (fmt_ts(t_first_actual), fmt_ts(t_last_actual)))
        print("points     : %d (grid) / %d (raw merged after filter)"
              % (nbins, len(g)))
        print("output     : %s" % out_path)

        if (SPIKE_THRESHOLD is not None
                and (SPIKE_FOLDERS is None or fname in SPIKE_FOLDERS)):
            out_path_new = os.path.join(out_dir,
                                        fname + "_full_%s_new.txt" % tag)
            nfix = fix_final_file(out_path, out_path_new)
            print("spike fix  : %d point(s) fixed in %s"
                  % (nfix, os.path.basename(out_path)))
            print("output_new : %s" % out_path_new)
        else:
            print("spike fix  : disabled (SPIKE_THRESHOLD = None or folder "
                  "not selected)")
        print("=" * 60)
        results.append(info)

    return results


def write_report(results, out_dir):
    done = [r for r in results if r["status"] == "ok"]
    left = [r for r in results if r["status"] != "ok"]

    lines = []
    lines.append("=" * 60)
    lines.append("start time filter report")
    lines.append("=" * 60)
    lines.append("START_TIME   : %s" % (START_TIME or "none (no filtering)"))
    lines.append("intervals    : %s"
                 % ", ".join("%gs" % v for v in INTERVALS))
    lines.append("written      : %d" % len(done))
    for r in done:
        lines.append("  + %-14s %-5s %s -> %s | clipped %d | lead %d bin(s) | %s"
                     % (r["folder"], "%gs" % r.get("interval", INTERVAL),
                        fmt_ts(r["start"]), fmt_ts(r["end"]),
                        r["dropped"], r["lead"], r["out"]))
    lines.append("not written  : %d" % len(left))
    for r in left:
        lines.append("  - %-14s %-5s %s"
                     % (r["folder"], "%gs" % r.get("interval", INTERVAL),
                        r["reason"]))
    for ln in lines:
        print(ln)

    if REPORT_NAME:
        path = os.path.join(out_dir, REPORT_NAME)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# merge_average.py report\n")
            fh.write("START_TIME = %s\n" % (START_TIME or "none"))
            fh.write("INTERVALS = %s\n"
                     % ", ".join("%gs" % v for v in INTERVALS))
            fh.write("written = %d, not_written = %d\n"
                     % (len(done), len(left)))
            for r in done:
                fh.write("write %-14s %-5s %s -> %s | clipped %d | lead %d | %s\n"
                         % (r["folder"], "%gs" % r.get("interval", INTERVAL),
                            fmt_ts(r["start"]), fmt_ts(r["end"]),
                            r["dropped"], r["lead"], r["out"]))
            for r in left:
                fh.write("skip  %-14s %-5s %s\n"
                         % (r["folder"], "%gs" % r.get("interval", INTERVAL),
                            r["reason"]))
        print("report       : %s" % path)


def main():
    ap = argparse.ArgumentParser(
        description="merge data files onto a 100 s / 10 s average grid")
    ap.add_argument("folders", nargs="*",
                    help="data folders; default: all subfolders of cwd")
    ap.add_argument("--year", type=int, default=None,
                    help="year of the measurements (file names have no year)")
    ap.add_argument("--intervals", type=float, nargs="*", default=None,
                    help="averaging intervals in seconds; default 100 10")
    ap.add_argument("--start-time", default=None,
                    help='grid anchor "mmdd-HHMMSS" (same as START_TIME), '
                         '"auto" reads laser_anchor.txt, "none" disables '
                         'filtering')
    ap.add_argument("--anchor-file", default=None,
                    help="file holding the auto anchor (default "
                         "laser_anchor.txt next to this script)")
    ap.add_argument("--out-dir", default=None,
                    help="where the *_full_*s.txt files are written "
                         "(default: cwd)")
    args = ap.parse_args()

    global START_TIME, INTERVALS, ANCHOR_NAME
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
        os.makedirs(out_dir, exist_ok=True)
    else:
        out_dir = _DEFAULT_OUT_DIR
    if args.intervals:
        INTERVALS = sorted(float(x) for x in args.intervals if float(x) > 0)
    if args.anchor_file:
        ANCHOR_NAME = args.anchor_file
    if args.start_time is not None:
        START_TIME = None if args.start_time.lower() in ("none", "") \
            else args.start_time

    if START_TIME == "auto":
        anchor_path = ANCHOR_NAME
        if not os.path.isabs(anchor_path):
            anchor_path = os.path.join(_ANCHOR_DIR, anchor_path)
        if not os.path.exists(anchor_path):
            sys.exit("START_TIME = auto but anchor file not found:\n  %s\n"
                     "  -> run ave_laser.py first" % anchor_path)
        with open(anchor_path) as fh:
            text = fh.readline().strip()
        _val, _used, _ = parse_time_tokens(text.split())
        if _used == 0:
            sys.exit("anchor file 的时间认不出来：%r\n  %s" % (text, anchor_path))
        stamp = _dt.datetime.fromtimestamp(float(_val))
        START_TIME = stamp.strftime("%m%d-%H%M%S")
        print("anchor file   : %s -> %s" % (anchor_path, START_TIME))

    if args.folders:
        folders = args.folders
    else:
        folders = sorted(
            d for d in glob.glob(os.path.join(_DEFAULT_FOLDER_DIR, "*"))
            if os.path.isdir(d) and not os.path.basename(d).startswith(".")
        )
    if not folders:
        sys.exit("no folders found")

    print("START_TIME = %s" % (START_TIME or "none (no filtering)"))
    print("intervals  = %s" % ", ".join("%gs" % v for v in INTERVALS))
    results = []
    for fld in folders:
        if not os.path.isdir(fld):
            print("warning: not a folder, skipped: %s" % fld)
            continue
        results.extend(process_folder(fld, out_dir,
                                      year_override=args.year,
                                      intervals=INTERVALS))

    write_report(results, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
