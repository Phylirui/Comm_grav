#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
try:
    import pipeline_config as cfg
except ImportError:
    sys.exit("找不到 pipeline_config.py，请把它和本脚本放在同一目录")

from dataloader import load_dataset


def read_laser_table(path):
    from dataloader import parse_time_tokens

    stamps, sig, ref = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            when, used, _text = parse_time_tokens(parts)
            if used == 0 or len(parts) < used + 2:
                continue
            try:
                value = float(parts[used])
                reference = float(parts[used + 1])
            except ValueError:
                continue
            stamps.append(when)
            sig.append(value)
            ref.append(reference)

    if not stamps:
        raise SystemExit("[build_dataset] 没有从 %s 读到数据" % path)
    order = np.argsort(stamps)
    return (np.asarray(stamps)[order], np.asarray(sig)[order],
            np.asarray(ref)[order])


def read_merged_table(path):
    rel, data = [], []
    start_epoch = None
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        text = line.strip()
        if text.startswith("#"):
            if "start" in text and "(epoch" in text:
                try:
                    start_epoch = float(text.split("(epoch")[1]
                                        .split(")")[0].strip())
                except (IndexError, ValueError):
                    start_epoch = None
            continue
        if not text:
            continue
        parts = text.split()
        if len(parts) < 3:
            continue
        try:
            t_rel = float(parts[0])
        except ValueError:
            continue
        vals = []
        for token in parts[2:]:
            try:
                vals.append(float(token))
            except ValueError:
                vals.append(np.nan)
        rel.append(t_rel)
        data.append(vals)

    if not rel:
        raise SystemExit("[build_dataset] 没有从 %s 读到数据" % path)

    width = max(len(r) for r in data)
    mat = np.full((len(data), width), np.nan)
    for i, row in enumerate(data):
        mat[i, :len(row)] = row
    rel = np.asarray(rel, dtype=float)
    order = np.argsort(rel)
    return rel[order], mat[order], start_epoch


def interp_limited(t_src, v_src, t_out, max_gap):
    ok = np.isfinite(v_src)
    if ok.sum() < 2:
        return np.full(t_out.shape, np.nan)
    ts, vs = t_src[ok], v_src[ok]
    out = np.interp(t_out, ts, vs)
    idx = np.searchsorted(ts, t_out)
    left = np.clip(idx - 1, 0, ts.size - 1)
    right = np.clip(idx, 0, ts.size - 1)
    dist = np.minimum(np.abs(t_out - ts[left]), np.abs(t_out - ts[right]))
    out = np.where(dist <= max_gap, out, np.nan)
    return out


def _count_rows(path):
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            n += 1
    return max(0, n - 1)


def _diagnose_gap(t, isig, iref, aux, names, k):
    cols = [("I_sig", isig), ("I_ref", iref)]
    for j, nm in enumerate(names):
        cols.append((nm, aux[:, j]))
    step = float(np.median(np.diff(t))) if t.size > 1 else 0.0
    print("  [诊断] 每一路的第一处缺口（按先后排）：")
    rows = []
    for nm, v in cols:
        good = np.isfinite(v)
        bad = np.flatnonzero(~good)
        if bad.size == 0:
            rows.append((t.size, nm, "整段完整", 0, 0.0))
            continue
        b0 = int(bad[0])
        b1 = b0
        while b1 + 1 < t.size and not good[b1 + 1]:
            b1 += 1
        rows.append((b0, nm, _fmt_time(t[b0], cfg.TIME_FORMAT),
                     int(bad.size), float(t[b1] - t[b0]) + step))
    rows.sort(key=lambda r: r[0])
    for b0, nm, when, cnt, dur in rows:
        extra = ""
        if cnt and dur > 0:
            extra = "  首段断 %.2f h" % (dur / 3600.0)
            if step > 0 and cnt > 1:
                extra += "（约少 %d 个输入文件）" % int(round(dur / 100.0))
        print("           %-14s %s   空点 %d 个%s" % (nm, when, cnt, extra))
    if rows and rows[0][0] < t.size:
        print("           -> 最早断的是 **%s**，build 就卡在它这里。"
              % rows[0][1])
        print("              要么把缺的那段原始文件补回来，要么把 "
              "pipeline_config.py 里\n"
              "              TRUNCATE_AT_FIRST_GAP 设成 False"
              "（保留整条网格、缺口写 nan，\n"
              "              回归时会自动丢掉含 nan 的行，不会污染拟合）。")


def load_existing_tide(path):
    if not os.path.exists(path):
        return {}
    keep = {}
    try:
        ds = load_dataset(path)
    except SystemExit:
        return {}
    for i in range(ds["n"]):
        value = ds["tide"][i]
        if np.isfinite(value):
            key = ds["t_abs"][i] if ds["t_abs"] else "%.3f" % ds["t"][i]
            keep[key] = value
    return keep


def build_one(interval, work_dir, data_dir, verbose=True, force=False):
    tag = "%ds" % int(interval)
    laser_path = os.path.join(work_dir, "laser_avg_%s.txt" % tag)
    if not os.path.exists(laser_path):
        raise SystemExit("[build_dataset] 缺少 %s（先跑 ave_laser.py）"
                         % laser_path)

    t_laser, isig, iref = read_laser_table(laser_path)
    n = t_laser.size

    blocks, names = [], []
    for folder, cols in cfg.AUX_SOURCES:
        base = os.path.join(work_dir, "%s_full_%s" % (folder, tag))
        path = base + "_new.txt" if os.path.exists(base + "_new.txt") \
            else base + ".txt"
        if not os.path.exists(path):
            print("  [警告] 缺少 %s，这些辅助道留空" % path)
            for j in cols:
                names.append("%s%d" % (folder, j))
                blocks.append(np.full(n, np.nan))
            continue
        print("  辅助道来源: %s" % os.path.basename(path))
        rel_src, mat, start_epoch = read_merged_table(path)
        anchor = start_epoch if start_epoch is not None else t_laser[0]
        t_src = rel_src + anchor
        for j in cols:
            if j - 1 >= mat.shape[1]:
                print("  [警告] %s 只有 %d 个 data 列，没有 data%d"
                      % (os.path.basename(path), mat.shape[1], j))
                blocks.append(np.full(n, np.nan))
            else:
                blocks.append(interp_limited(t_src, mat[:, j - 1], t_laser,
                                             cfg.MAX_INTERP_GAP_SEC))
            names.append("%s%d" % (folder, j))

    aux = np.column_stack(blocks) if blocks else np.empty((n, 0))

    complete = np.isfinite(isig) & np.isfinite(iref)
    if aux.size:
        complete &= np.isfinite(aux).all(axis=1)
    n_keep = n
    gap_at = None
    if not complete.all():
        bad = np.flatnonzero(~complete)
        n_keep = int(bad[0])
        gap_at = _fmt_time(t_laser[n_keep], cfg.TIME_FORMAT)
        _diagnose_gap(t_laser, isig, iref, aux, names, n_keep)
    if getattr(cfg, "TRUNCATE_AT_FIRST_GAP", True) and n_keep < n:
        print("  [截断] 第 %d 行（%s）起数据不完整，后面 %d 行不要"
              % (n_keep + 1, gap_at, n - n_keep))
        t_laser, isig, iref = t_laser[:n_keep], isig[:n_keep], iref[:n_keep]
        aux = aux[:n_keep]
        n = n_keep
    elif n_keep < n:
        print("  [提示] 第 %d 行（%s）起有 %d 行不完整（TRUNCATE 关闭，保留为 nan）"
              % (n_keep + 1, gap_at, n - n_keep))
    if n == 0:
        raise SystemExit("  [错误] 第一行数据就不完整，%s 没法生成" % tag)

    out_path = os.path.join(data_dir, "data_%s.txt" % tag)
    old_n = _count_rows(out_path)
    if old_n and n < old_n * 0.9 and not force:
        raise SystemExit(
            "  [拒绝覆盖] %s 现在有 %d 行，这次只拼出 %d 行。\n"
            "             真要覆盖请加 --force（旧内容会先备份成 .bak）。\n"
            "             如果只是想缩短记录，先手工把旧文件改名。"
            % (os.path.basename(out_path), old_n, n))
    old_tide = load_existing_tide(out_path)
    tide = np.full(n, cfg.TIDE_PLACEHOLDER, dtype=float)
    kept = 0
    for i in range(n):
        key = _fmt_time(t_laser[i], cfg.TIME_FORMAT)
        if key in old_tide:
            tide[i] = old_tide[key]
            kept += 1

    _write_dataset(out_path, t_laser, isig, tide, iref, aux, names, interval)

    print("  %-16s %d 行   %s .. %s"
          % (os.path.basename(out_path), n,
             _fmt_time(t_laser[0], cfg.TIME_FORMAT),
             _fmt_time(t_laser[-1], cfg.TIME_FORMAT)))
    print("     辅助道 : %s" % ", ".join(names))
    na_aux = int((~np.isfinite(aux)).sum()) if aux.size else 0
    print("     空白值 : tide %d 个%s, aux %d 个"
          % (int((~np.isfinite(tide)).sum()),
             "（已保留旧文件 %d 个）" % kept if kept else "（待你填）",
             na_aux))
    if n > 1:
        dt = np.median(np.diff(t_laser))
        print("     间隔   : 中位 %.1f s（期望 %g s）" % (dt, interval))
    return dict(path=out_path, n=n, tide_filled=int(np.isfinite(tide).sum()),
                kept=kept, names=names)


def _fmt_time(epoch, fmt):
    from datetime import datetime
    return datetime.fromtimestamp(epoch).strftime(fmt)


def _write_dataset(path, t, isig, tide, iref, aux, names, interval):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# data_%ds.txt  由 build_dataset.py 生成\n"
                     % int(interval))
        handle.write("# 列布局: 1 绝对时间 | 2 I_sig | 3 tide [nm/s^2] | "
                     "4 I_ref | 5.. 辅助道\n")
        handle.write("# 辅助道: %s\n" % ", ".join(names))
        handle.write("# tide 是外部理论潮汐（ETGTAB），骨架里写 nan；"
                     "填好后重跑本脚本会按时间戳保留\n")
        handle.write("# time\tI_sig\ttide\tI_ref\t%s\n" % "\t".join(names))
        for i in range(t.size):
            row = [_fmt_time(t[i], cfg.TIME_FORMAT),
                   "%.9g" % isig[i],
                   "nan" if not np.isfinite(tide[i]) else "%.9g" % tide[i],
                   "%.9g" % iref[i]]
            for j in range(aux.shape[1]):
                v = aux[i, j]
                row.append("nan" if not np.isfinite(v) else "%.9g" % v)
            handle.write("\t".join(row) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="拼装 data_100s.txt / data_10s.txt")
    ap.add_argument("--work-dir", default=cfg.WORK_DIR,
                    help="存放 laser_avg_* 与 *_full_* 的目录")
    ap.add_argument("--data-dir", default=cfg.DATA_DIR,
                    help="data_*.txt 输出目录")
    ap.add_argument("--intervals", type=float, nargs="*", default=None,
                    help="要拼装的间隔，默认用 pipeline_config.INTERVALS")
    ap.add_argument("--force", action="store_true",
                    help="即使新结果比现有 data_*.txt 短很多也照样覆盖"
                         "（默认拒绝，防止在测试目录里把长记录覆盖成短的）")
    a = ap.parse_args(argv)

    intervals = a.intervals or cfg.INTERVALS
    os.makedirs(a.data_dir, exist_ok=True)
    cfg.banner("build_dataset：拼装 data_<间隔>s.txt")
    print("work dir : %s" % a.work_dir)
    print("data dir : %s" % a.data_dir)

    made = {}
    for interval in sorted(intervals, reverse=True):
        if cfg.VERBOSE:
            print("\n[间隔 %g s]" % interval)
        made[interval] = build_one(interval, a.work_dir, a.data_dir,
                                   force=a.force)

    print("\n完成：")
    for interval, info in made.items():
        filled = info["tide_filled"]
        state = ("tide 已填满 (%d/%d)" % (filled, info["n"]) if filled == info["n"]
                 else "tide %d/%d，剩余待填" % (filled, info["n"]))
        print("  %-22s %5d 行   %s" % (os.path.basename(info["path"]),
                                       info["n"], state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
