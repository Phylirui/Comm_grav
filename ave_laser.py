#!/usr/bin/env python3

import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
try:
    import pipeline_config as _pc
    OUT_DIR = _pc.WORK_DIR
    DATA_DIR = _pc.LASER_DIR
except Exception:
    OUT_DIR = os.path.normpath(os.path.join(BASE_DIR, os.pardir,
                                            "data", "intermediate"))
    DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, os.pardir, "laser"))

OUT_FILES = {10: os.path.join(OUT_DIR, "laser_avg_10s.txt"),
             100: os.path.join(OUT_DIR, "laser_avg_100s.txt")}
WINDOWS = [10, 100]

STATE_FILE = "laser_avg_state.json"
STATE_VERSION = 1

ANCHOR_MODE = "data_start"
ANCHOR_TIME = "2026-10-06 00:20:33"

LABEL_AT = "start"

FILE_NAME_OFFSET_SEC = 0.0

YEAR_SEARCH_LEVELS = 4
YEAR_FALLBACK = 2026
YEAR_ROLLOVER = True

EXPECTED_RATE_HZ = 100.0
EXPECTED_DURATION_SEC = 100.0
SAMPLES_PER_FILE_TOLERANCE = 20
DURATION_TOLERANCE_SEC = 5.0
GAP_TOLERANCE_SEC = 0.05
BIG_GAP_SEC = 10.0
COMPLETE_WINDOW_FRACTION = 0.98
DROP_SHORT_WINDOWS = False
PRINT_LEAST_FILLED = 12

SKIP_BOUNDARY_DUPLICATE = True
TIMESTAMP_STYLE = "space"
TIME_ZONE = None
WRITE_HEADER = False
PRINT_SAMPLE_COUNT = False
PROGRESS_EVERY = 500

_TZ = timezone(timedelta(hours=TIME_ZONE)) if TIME_ZONE is not None else None


def parse_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="laser 100 Hz 记录 -> 10 s / 100 s 平均表")
    ap.add_argument("--data-dir", default=None,
                    help="100 Hz 原始记录目录（默认脚本上一级的 laser/）")
    ap.add_argument("--out-dir", default=None,
                    help="平均表输出目录（默认脚本所在目录）")
    ap.add_argument("--windows", type=int, nargs="*", default=None,
                    help="平均间隔，可给多个，默认 10 100")
    ap.add_argument("--year", type=int, default=None,
                    help="数据年份（文件名里没有年）；不给则自动推断")
    ap.add_argument("--anchor-time", default=None,
                    help='把网格钉在这个时刻，如 "2026-10-06 00:20:33"')
    ap.add_argument("--label-at", choices=["start", "end"], default=None,
                    help="时间列标窗口起点还是终点")
    ap.add_argument("--rebuild", action="store_true",
                    help="忽略 %s，把 laser/ 里所有文件重新平均一遍" % STATE_FILE)
    ap.add_argument("--quiet", action="store_true", help="少打印")
    return ap.parse_args(argv)


def apply_args(args):
    global DATA_DIR, OUT_DIR, WINDOWS, OUT_FILES, YEAR_FALLBACK
    global ANCHOR_MODE, ANCHOR_TIME, LABEL_AT, PROGRESS_EVERY
    if args.data_dir:
        DATA_DIR = os.path.abspath(args.data_dir)
    if args.out_dir:
        OUT_DIR = os.path.abspath(args.out_dir)
    if args.windows:
        WINDOWS = sorted(int(w) for w in args.windows if int(w) > 0)
    if args.year is not None:
        YEAR_FALLBACK = int(args.year)
    if args.label_at:
        LABEL_AT = args.label_at
    if args.anchor_time:
        ANCHOR_MODE = "fixed"
        ANCHOR_TIME = args.anchor_time
    OUT_FILES = {w: os.path.join(OUT_DIR, "laser_avg_%ds.txt" % w)
                 for w in WINDOWS}


_NAME_PATTERNS = [
    (re.compile(r"^(?P<Y>\d{4})[-_./]?(?P<m>\d{2})[-_./]?(?P<d>\d{2})"
                r"[-_T ]?(?P<H>\d{2})[-_.:]?(?P<M>\d{2})[-_.:]?(?P<S>\d{2})"
                r"(?:[-_.](?P<f>\d{1,6}))?"), True),
    (re.compile(r"^(?P<y>\d{2})(?P<m>\d{2})(?P<d>\d{2})"
                r"[-_T ]?(?P<H>\d{2})[-_.:]?(?P<M>\d{2})[-_.:]?(?P<S>\d{2})"
                r"(?:[-_.](?P<f>\d{1,6}))?"), True),
    (re.compile(r"^(?P<m>\d{2})(?P<d>\d{2})"
                r"[-_T ]?(?P<H>\d{2})[-_.:]?(?P<M>\d{2})[-_.:]?(?P<S>\d{2})"
                r"(?:[-_.](?P<f>\d{1,6}))?"), False),
]

_FALLBACK_FORMATS = [
    ("%Y%m%d_%H%M%S", True), ("%Y-%m-%d_%H-%M-%S", True),
    ("%Y%m%d%H%M%S", True), ("%Y-%m-%d %H:%M:%S", True),
    ("%m%d_%H%M%S", False), ("%m%d-%H%M%S", False), ("%m%d-%H-%M-%S", False),
]

_ANCHOR_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M")


def infer_year(folder_name):
    text = os.path.basename(os.path.normpath(folder_name))
    match = re.fullmatch(r"(\d{2})(\d{2})(\d{2})", text)
    if match:
        return 2000 + int(match.group(1)), (int(match.group(2)), int(match.group(3)))
    match = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", text)
    if match:
        return int(match.group(1)), (int(match.group(2)), int(match.group(3)))
    return YEAR_FALLBACK, None


def find_folder_date(*start_paths):
    seen = set()
    for start in start_paths:
        current = os.path.abspath(start)
        for _ in range(YEAR_SEARCH_LEVELS):
            parent = os.path.dirname(current)
            if parent == current or parent in seen:
                break
            seen.add(parent)
            year, month_day = infer_year(parent)
            if month_day is not None:
                return year, month_day
            current = parent
    return YEAR_FALLBACK, None


def parse_name(name):
    stem = os.path.splitext(name)[0]

    for pattern, has_year in _NAME_PATTERNS:
        match = pattern.match(stem)
        if not match:
            continue
        g = match.groupdict()
        year = None
        if has_year:
            if g.get("Y"):
                year = int(g["Y"])
            else:
                two = int(g["y"])
                year = 2000 + two - (100 if two >= 70 else 0)
        fields = {"month": int(g["m"]), "day": int(g["d"]), "hour": int(g["H"]),
                  "minute": int(g["M"]), "second": int(g["S"]),
                  "micro": int(g["f"].ljust(6, "0")) if g.get("f") else 0,
                  "year": year, "name": name}
        try:
            datetime(2000, fields["month"], fields["day"])
        except ValueError:
            continue
        return fields

    for fmt, has_year in _FALLBACK_FORMATS:
        try:
            stamp = datetime.strptime(stem, fmt)
        except ValueError:
            continue
        return {"month": stamp.month, "day": stamp.day, "hour": stamp.hour,
                "minute": stamp.minute, "second": stamp.second,
                "micro": stamp.microsecond, "year": stamp.year if has_year else None,
                "name": name}
    return None


def assign_years(records, folder_year, rollover):
    yearless = [r for r in records if r["year"] is None]
    yearless.sort(key=lambda r: (r["month"], r["day"], r["hour"], r["minute"],
                                 r["second"], r["micro"]))
    year, previous, wraps = folder_year, None, []
    for r in yearless:
        key = (r["month"], r["day"], r["hour"], r["minute"], r["second"], r["micro"])
        if previous is not None and key < previous and rollover:
            year += 1
            wraps.append(r["name"])
        previous = key
        r["year"] = year
    return wraps


def resolve_anchor(mode, text):
    if mode == "wall_clock":
        return 0.0, "wall clock (00, 10, 20 ... s)"
    if mode == "fixed":
        for fmt in _ANCHOR_FORMATS:
            try:
                stamp = datetime.strptime(text.strip(), fmt)
            except ValueError:
                continue
            return stamp.replace(tzinfo=_TZ).timestamp(), "fixed at " + text.strip()
        sys.exit("ANCHOR_TIME must look like 2026-10-06 00:20:33, got: %r" % text)
    if mode != "data_start":
        sys.exit("ANCHOR_MODE must be data_start, wall_clock or fixed, got: %r" % mode)
    return None, "first sample of the data"


def to_epoch(stamp):
    return stamp.replace(tzinfo=_TZ).timestamp()


def fmt_time(epoch_sec):
    ms = int(round(epoch_sec * 1000.0))
    stamp = datetime.fromtimestamp(ms // 1000, _TZ).replace(
        microsecond=(ms % 1000) * 1000)
    text = stamp.strftime("%Y-%m-%dT%H:%M:%S" if TIMESTAMP_STYLE == "iso"
                          else "%Y-%m-%d %H:%M:%S")
    if stamp.microsecond:
        text += ".%03d" % (stamp.microsecond // 1000)
    return text


def read_table(path):
    rows = []
    with open(path, "r", errors="ignore") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    return rows


def accumulate(rows_abs, anchor, window, acc):
    get = acc.get
    for abs_t, ref, sig in rows_abs:
        base = anchor + math.floor((abs_t - anchor) / window) * window
        key = int(round(base * 1000.0))
        cell = get(key)
        if cell is None:
            acc[key] = [sig, ref, 1]
        else:
            cell[0] += sig
            cell[1] += ref
            cell[2] += 1


def write_table(path, acc, label_offset, keep_lines=None):
    keys = sorted(acc)
    with open(path, "w", encoding="utf-8") as handle:
        if WRITE_HEADER:
            handle.write("# time\tsignal\treference%s\n"
                         % ("\tcount" if PRINT_SAMPLE_COUNT else ""))
        if keep_lines:
            handle.writelines(keep_lines)
        for key in keys:
            sig_sum, ref_sum, count = acc[key]
            fields = [fmt_time(key / 1000.0 + label_offset),
                      "%.9g" % (sig_sum / count), "%.9g" % (ref_sum / count)]
            if PRINT_SAMPLE_COUNT:
                fields.append("%d" % count)
            handle.write("\t".join(fields) + "\n")
    return len(keep_lines or []) + len(keys)


def names_fingerprint(pairs):
    h = hashlib.sha256()
    for name, size in pairs:
        h.update(("%s\t%s\n" % (name, size)).encode("utf-8", "replace"))
    return h.hexdigest()


def file_sizes(data_dir, names):
    out = []
    for name in names:
        try:
            out.append(os.path.getsize(os.path.join(data_dir, name)))
        except OSError:
            out.append(-1)
    return out


def load_state(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            st = json.load(handle)
    except Exception as err:
        print("NOTE: %s 读不动（%s），这次全量重跑"
              % (os.path.basename(path), err))
        return None
    if not isinstance(st, dict) or st.get("version") != STATE_VERSION:
        print("NOTE: %s 是旧版本，这次全量重跑" % os.path.basename(path))
        return None
    return st


def save_state(path, st):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(st, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, path)


def plan_incremental(st, entries, data_dir, sizes):
    if st is None:
        return None, "没有上一次的状态文件"
    checks = [
        ("data_dir", os.path.abspath(st.get("data_dir") or ""),
         os.path.abspath(data_dir)),
        ("windows", list(st.get("windows") or []), list(WINDOWS)),
        ("label_at", st.get("label_at"), LABEL_AT),
        ("anchor_mode", st.get("anchor_mode"), ANCHOR_MODE),
        ("anchor_time", st.get("anchor_time"), ANCHOR_TIME),
        ("timestamp_style", st.get("timestamp_style"), TIMESTAMP_STYLE),
        ("write_header", bool(st.get("write_header")), bool(WRITE_HEADER)),
        ("print_sample_count", bool(st.get("print_sample_count")),
         bool(PRINT_SAMPLE_COUNT)),
        ("drop_short_windows", bool(st.get("drop_short_windows")),
         bool(DROP_SHORT_WINDOWS)),
    ]
    for what, old, now in checks:
        if old != now:
            return None, "%s 变了（%r -> %r）" % (what, old, now)

    n_old = int(st.get("n_files") or 0)
    cur_names = [n for _e, _s, n in entries]
    if n_old <= 0:
        return None, "状态文件里没有已处理的文件"
    if len(cur_names) < n_old:
        return None, ("现在的文件数 %d 比上次的 %d 还少"
                      % (len(cur_names), n_old))
    if names_fingerprint(list(zip(cur_names[:n_old], sizes[:n_old]))) \
            != st.get("names_sha256"):
        return None, ("前 %d 个文件（名字或字节数）和上次对不上 —— "
                      "中间加过/删过/被重写过" % n_old)
    if not st.get("tails"):
        return None, "状态文件里没有边界窗口"
    return n_old, "接着上次往下加"


def keep_old_lines(path, drop_label):
    if not os.path.exists(path) or drop_label is None:
        return []
    kept = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            if not line.strip():
                continue
            first = line.rstrip("\n").split("\t")[0].strip()
            if first == drop_label:
                continue
            kept.append(line if line.endswith("\n") else line + "\n")
    return kept


def main(argv=None):
    args = parse_args(argv)
    apply_args(args)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("script dir    : %s" % BASE_DIR)
    print("data dir      : %s" % DATA_DIR)
    print("output dir    : %s" % OUT_DIR)
    if not os.path.isdir(DATA_DIR):
        sys.exit("data folder not found: %s\n"
                 "  -> set DATA_DIR at the top of this script to the folder that"
                 " holds the txt files." % DATA_DIR)
    names = sorted(n for n in os.listdir(DATA_DIR) if n.lower().endswith(".txt"))
    if not names:
        sys.exit("no .txt file in " + DATA_DIR)
    print("files found   : %d" % len(names))

    folder_year, folder_md = find_folder_date(DATA_DIR, BASE_DIR)
    if folder_md is not None:
        print("run folder date (campaign start) : %04d-%02d-%02d"
              % (folder_year, folder_md[0], folder_md[1]))
    else:
        print("run folder date (campaign start) : not found, year = %d"
              % folder_year)

    records, bad = [], []
    for name in names:
        fields = parse_name(name)
        if fields is None:
            bad.append(name)
        else:
            records.append(fields)
    if bad:
        print("WARNING: %d file(s) skipped, no date and time found in the name:"
              % len(bad))
        for name in bad[:10]:
            print("    " + name)
        if len(bad) > 10:
            print("    ... and %d more" % (len(bad) - 10))
    if not records:
        sys.exit("nothing to average")

    wraps = assign_years(records, folder_year, YEAR_ROLLOVER)
    if wraps:
        print("NOTE: month/day wrapped around at %d point(s), one year added"
              " there, first at %s" % (len(wraps), wraps[0]))

    entries, skipped = [], []
    for r in records:
        try:
            stamp = datetime(r["year"], r["month"], r["day"], r["hour"],
                             r["minute"], r["second"], r["micro"])
        except ValueError as err:
            skipped.append("%s (%s)" % (r["name"], err))
            continue
        entries.append((to_epoch(stamp), stamp, r["name"]))
    if skipped:
        print("WARNING: %d file(s) skipped, impossible date:" % len(skipped))
        for text in skipped[:10]:
            print("    " + text)
    if not entries:
        sys.exit("nothing to average")
    entries.sort(key=lambda item: (item[0], item[2]))

    first_epoch, first_stamp, first_name = entries[0]
    last_epoch, _last_stamp, last_name = entries[-1]
    print("first file    : %s  (%s)" % (fmt_time(first_epoch), first_name))
    print("last file     : %s  (%s)" % (fmt_time(last_epoch), last_name))
    print("record span   : %.3f days" % ((last_epoch - first_epoch) / 86400.0))
    print("time column   : %s of each averaging window" % LABEL_AT)

    anchor, anchor_text = resolve_anchor(ANCHOR_MODE, ANCHOR_TIME)
    if anchor is not None:
        print("window anchor : %s = %s" % (anchor_text, fmt_time(anchor)))

    if len(entries) > 1:
        gaps = [(e1 - e0, n1)
                for (e0, _s0, _n0), (e1, _s1, n1) in zip(entries, entries[1:])]
        values = sorted(g[0] for g in gaps)
        print("median gap between records : %.3f s" % values[len(values) // 2])
        odd = [g for g in gaps
               if abs(g[0] - EXPECTED_DURATION_SEC) > GAP_TOLERANCE_SEC]
        if odd:
            big = [g for g in odd
                   if abs(g[0] - EXPECTED_DURATION_SEC) >= BIG_GAP_SEC]
            small = [g for g in odd if g not in big]

            print("%d record-to-record gap(s) deviate from %.0f s by more than"
                  " %.2f s:" % (len(odd), EXPECTED_DURATION_SEC, GAP_TOLERANCE_SEC))

            mx = max(odd, key=lambda g: abs(g[0] - EXPECTED_DURATION_SEC))
            print("  最大偏差 : %+8.3f s   next record %s"
                  % (mx[0] - EXPECTED_DURATION_SEC, mx[1]))

            if big:
                print("  ---- |偏差| >= %.0f s（约等于整数倍记录时长）"
                      "的全部列出来，按严重程度排序 ----" % BIG_GAP_SEC)
                for gap, name in sorted(
                        big, key=lambda g: -abs(g[0] - EXPECTED_DURATION_SEC)):
                    dev = gap - EXPECTED_DURATION_SEC
                    n_missing = int(round(dev / EXPECTED_DURATION_SEC))
                    hint = ""
                    if n_missing > 0:
                        hint = "   <- 疑似少了 %d 个文件" % n_missing
                    elif n_missing < 0:
                        hint = "   <- 疑似多了 %d 个文件/重叠" % (-n_missing)
                    print("    %+9.3f s   next record %-22s%s"
                          % (dev, name, hint))
            else:
                print("  ---- 没有 |偏差| >= %.0f s 的缺口：没有丢文件 ----"
                      % BIG_GAP_SEC)

            if small:
                print("  ---- %.2f s < |偏差| < %.0f s：%d 处（文件名秒取整，"
                      "不是丢文件；最多打印 %d 条）----"
                      % (GAP_TOLERANCE_SEC, BIG_GAP_SEC, len(small),
                         PRINT_LEAST_FILLED))
                for gap, name in small[:PRINT_LEAST_FILLED]:
                    print("    %+8.3f s   next record %s"
                          % (gap - EXPECTED_DURATION_SEC, name))
                if len(small) > PRINT_LEAST_FILLED:
                    print("    ... 其余 %d 条同样是这个量级"
                          % (len(small) - PRINT_LEAST_FILLED))
            print("  negative = the two records overlap, the repeated samples are")
            print("  dropped; positive = samples are missing between them.")
        else:
            print("all records follow each other after exactly 100 s")

    state_path = os.path.join(OUT_DIR, STATE_FILE)
    all_names = [n for _e, _s, n in entries]
    sizes = file_sizes(DATA_DIR, all_names)
    st = None if args.rebuild else load_state(state_path)
    inc_reason = ""
    if args.rebuild:
        n_old, inc_reason = None, "--rebuild"
    else:
        n_old, inc_reason = plan_incremental(st, entries, DATA_DIR, sizes)
    print("build mode    : %s" % ("增量（只读新文件）" if n_old else "全量"))
    print("               %s" % inc_reason)
    todo = entries if n_old is None else entries[n_old:]

    acc = {w: {} for w in WINDOWS}
    total_samples = duplicates = empty = 0
    durations, file_samples = [], []
    prev_files = prev_samples = 0
    if n_old:
        anchor = st.get("anchor_epoch")
        anchor_text = "上次的锚点"
        last_abs = float(st.get("last_abs", -float("inf")))
        for w in WINDOWS:
            t = (st.get("tails") or {}).get(str(w))
            if t:
                acc[w][int(t["key"])] = [float(t["sum_sig"]),
                                         float(t["sum_ref"]), int(t["n"])]
        stats = st.get("stats") or {}
        duplicates = int(stats.get("duplicates", 0))
        empty = int(stats.get("empty_files", 0))
        epoch_column_seen = bool(stats.get("epoch_column_seen", False))
        total_samples = int(stats.get("total_samples", 0))
        prev_files = int(stats.get("n_files_sampled", 0))
        prev_samples = int(stats.get("n_samples_per_file", 0))
        print("new files     : %d 个（已有 %d 个，跳过不重读）"
              % (len(todo), n_old))
    else:
        last_abs = -float("inf")
        epoch_column_seen = False

    for index, (start_epoch, _stamp, name) in enumerate(todo, 1):
        rows = read_table(os.path.join(DATA_DIR, name))
        if not rows:
            empty += 1
            print("WARNING: no numeric data in " + name)
            continue
        time_column = [r[0] for r in rows]
        durations.append(max(time_column) - min(time_column))
        offset = FILE_NAME_OFFSET_SEC
        if min(time_column) > 1e6:
            offset -= start_epoch
            epoch_column_seen = True
        start = start_epoch + offset

        if anchor is None:
            anchor = start + min(time_column)
            print("window anchor : %s = %s" % (anchor_text, fmt_time(anchor)))

        clean = []
        previous = last_abs
        for t, ref, sig in rows:
            abs_t = start + t
            if SKIP_BOUNDARY_DUPLICATE and abs_t <= previous + 1e-6:
                duplicates += 1
                continue
            previous = abs_t
            clean.append((abs_t, ref, sig))
        last_abs = previous
        file_samples.append((len(clean), name))
        if not clean:
            continue

        for window in WINDOWS:
            accumulate(clean, anchor, window, acc[window])
        total_samples += len(clean)

        if PROGRESS_EVERY and index % PROGRESS_EVERY == 0:
            print("  %d / %d new files ..." % (index, len(todo)))
            sys.stdout.flush()

    if epoch_column_seen:
        print("NOTE: for some file(s) the first column looks like absolute epoch"
              " time, the file name was ignored for the time of day.")
    print("files read    : %d%s"
          % (len(file_samples),
             "  (这次读的；累计 %d)" % (prev_files + len(file_samples))
             if n_old else ""))
    print("samples kept  : %d%s"
          % (total_samples,
             "  (含上次的 %d)" % (total_samples - sum(c for c, _ in file_samples))
             if n_old else ""))
    if duplicates:
        print("samples dropped (overlap with the previous record): %d" % duplicates)
    if empty:
        print("empty file(s) : %d" % empty)

    expected_file_samples = int(EXPECTED_RATE_HZ * EXPECTED_DURATION_SEC)
    if file_samples:
        values = sorted(c for c, _n in file_samples)
        print("samples per file min/median/max = %d/%d/%d (expected %d)%s"
              % (values[0], values[len(values) // 2], values[-1],
                 expected_file_samples, "  <- 这次读的文件" if n_old else ""))
        odd = [(c, n) for c, n in file_samples
               if abs(c - expected_file_samples) > SAMPLES_PER_FILE_TOLERANCE]
        if odd:
            print("%d file(s) hold a different number of samples, first ones:"
                  % len(odd))
            for count, name in odd[:PRINT_LEAST_FILLED]:
                print("    %s  %d samples (%+d)" % (name, count,
                                                    count - expected_file_samples))
    off = [d for d in durations
           if abs(d - EXPECTED_DURATION_SEC) > DURATION_TOLERANCE_SEC]
    if off:
        print("WARNING: %d record(s) span more or less than %.0f s by more than"
              " %.0f s (min %.3f, max %.3f)"
              % (len(off), EXPECTED_DURATION_SEC, DURATION_TOLERANCE_SEC,
                 min(durations), max(durations)))

    report = {}
    for window in WINDOWS:
        cells = acc[window]
        if not cells:
            print("%3d s window  : no data" % window)
            continue
        label_offset = float(window) if LABEL_AT == "end" else 0.0
        expected = EXPECTED_RATE_HZ * window
        threshold = COMPLETE_WINDOW_FRACTION * expected
        keys = sorted(cells)
        edges = (keys[0], keys[-1])
        short = sorted((cells[k][2], k) for k in keys if cells[k][2] < threshold)
        interior = [k for _c, k in short if k not in edges]
        if DROP_SHORT_WINDOWS and short:
            for _c, k in short:
                del cells[k]
            keys = sorted(cells)
        keep_lines = None
        if n_old:
            drop = fmt_time(int((st["tails"][str(window)])["key"]) / 1000.0
                            + label_offset)
            keep_lines = keep_old_lines(OUT_FILES[window], drop)
        rows_written = write_table(OUT_FILES[window], cells, label_offset,
                                   keep_lines)
        counts = [cells[k][2] for k in keys]
        first_label = (keep_lines[0].rstrip("\n").split("\t")[0].strip()
                       if keep_lines
                       else fmt_time(keys[0] / 1000.0 + label_offset))
        if keep_lines is None:
            note = ""
        else:
            note = "（新增 %d 行，重算边界 1 行）" % max(0, len(keys) - 1)
        print("%3d s window  : %d row(s) written%s, %s .. %s"
              % (window, rows_written, note,
                 first_label, fmt_time(keys[-1] / 1000.0 + label_offset)))
        print("    samples per window min/median/max = %d/%d/%d (expected %.0f)%s"
              % (min(counts), counts[len(counts) // 2], max(counts), expected,
                 "  <- 这次读进来的部分" if n_old else ""))
        print("    row(s) below %.0f%% of the expected samples: %d  ->  %d are"
              " interior (missing data), %d are the first/last window"
              % (100 * COMPLETE_WINDOW_FRACTION, len(short), len(interior),
                 len(short) - len(interior)))
        if DROP_SHORT_WINDOWS and short:
            print("    short window(s) not written (DROP_SHORT_WINDOWS = True)")
        print("    samples in this table: %d, the same number of rows gapless"
              " would hold %d (%+d)"
              % (sum(counts), rows_written * int(expected),
                 sum(counts) - rows_written * int(expected)))
        for count, key in short[:PRINT_LEAST_FILLED]:
            print("      %s  %6d samples (%5.1f%% of expected)  %s"
                  % (fmt_time(key / 1000.0 + label_offset), count,
                     100.0 * count / expected,
                     "edge window" if key in edges else "missing data"))
        print("    written -> %s" % OUT_FILES[window])
        report[str(window)] = dict(
            rows=rows_written, samples=int(sum(counts)),
            count_min=int(min(counts)), count_max=int(max(counts)),
            short=[[fmt_time(k / 1000.0 + label_offset), int(c)]
                   for c, k in short])

    if anchor is not None:
        anchor_path = os.path.join(OUT_DIR, "laser_anchor.txt")
        with open(anchor_path, "w", encoding="utf-8") as handle:
            handle.write("%s\n" % fmt_time(anchor))
        print("anchor        : %s" % fmt_time(anchor))
        print("anchor file   : %s" % anchor_path)

    tails = {}
    for w in WINDOWS:
        if acc[w]:
            k = max(acc[w])
            sig_sum, ref_sum, n = acc[w][k]
            tails[str(w)] = dict(key=int(k), sum_sig=sig_sum, sum_ref=ref_sum,
                                 n=int(n))
    n_old_eff = n_old or 0
    st_out = dict(
        version=STATE_VERSION,
        generated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        data_dir=os.path.abspath(DATA_DIR),
        out_dir=os.path.abspath(OUT_DIR),
        windows=list(WINDOWS),
        label_at=LABEL_AT,
        anchor_mode=ANCHOR_MODE,
        anchor_time=ANCHOR_TIME,
        timestamp_style=TIMESTAMP_STYLE,
        write_header=bool(WRITE_HEADER),
        print_sample_count=bool(PRINT_SAMPLE_COUNT),
        drop_short_windows=bool(DROP_SHORT_WINDOWS),
        anchor_epoch=anchor,
        anchor=fmt_time(anchor) if anchor is not None else None,
        range=dict(
            start_time=fmt_time(first_epoch),
            start_file=first_name,
            end_time=fmt_time(last_epoch),
            end_file=last_name,
            span_days=round((last_epoch - first_epoch) / 86400.0, 4),
            n_files=len(entries),
            last_processed_file=(todo[-1][2] if todo else None),
            last_processed_time=(fmt_time(todo[-1][0]) if todo else None),
        ),
        n_files=len(all_names),
        names_sha256=names_fingerprint(list(zip(all_names, sizes))),
        last_abs=last_abs,
        tails=tails,
        stats=dict(
            duplicates=duplicates, empty_files=empty,
            epoch_column_seen=epoch_column_seen,
            total_samples=total_samples,
            n_files_sampled=prev_files + len(file_samples),
            n_samples_per_file=prev_samples + len(file_samples),
            per_window=report,
        ),
    )
    save_state(state_path, st_out)
    print("state file    : %s" % state_path)
    print("                %s .. %s   %d 个文件   %.3f 天"
          % (fmt_time(first_epoch), fmt_time(last_epoch), len(entries),
             (last_epoch - first_epoch) / 86400.0))
    print("                下次再跑只会处理新增的 .txt；要我重头做就加 --rebuild")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
