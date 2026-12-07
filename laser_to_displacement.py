#!/usr/bin/env python3

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

try:
    import pipeline_config as _pc
    _ROOT = _pc.ROOT
    _DEF_LASER = _pc.LASER_DIR
    _DEF_OUT = getattr(_pc, "DISPLACEMENT_DIR",
                       os.path.join(_pc.ROOT, "displacement"))
    _DEF_COEFF = os.path.join(_pc.OUT_DIR, "calib_coefficients_%ds.json"
                              % getattr(_pc, "DISPLACEMENT_CALIB_INTERVAL", 10))
    _DEF_RATE = float(getattr(_pc, "DISPLACEMENT_RATE_HZ", 20.0))
    _DEF_BLOCK = float(getattr(_pc, "DISPLACEMENT_BLOCK_SEC", 500.0))
    _YEAR = _pc.YEAR
except Exception:
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _DEF_LASER = os.path.join(_ROOT, "laser")
    _DEF_OUT = os.path.join(_ROOT, "displacement")
    _DEF_COEFF = os.path.join(_ROOT, "pipeline_out",
                              "calib_coefficients_10s.json")
    _DEF_RATE, _DEF_BLOCK, _YEAR = 20.0, 500.0, 2026

LUT_MARGIN_NM = 60.0
LUT_POINTS = 400001
NEWTON_STEPS = 4


def parse_start_time(name, year):
    stem = os.path.splitext(os.path.basename(name))[0]
    m = re.match(r"^(\d{2})(\d{2})[-_T ]?(\d{2})[-_.:]?(\d{2})[-_.:]?(\d{2})",
                 stem)
    if not m:
        return None
    mo, da, ho, mi, se = (int(x) for x in m.groups())
    try:
        return datetime(year, mo, da, ho, mi, se).timestamp()
    except ValueError:
        return None


def fmt_start(epoch):
    return datetime.fromtimestamp(epoch).strftime("%m%d-%H%M%S")


def read_laser_file(path):
    try:
        m = np.loadtxt(path, ndmin=2)
    except Exception:
        m = np.loadtxt(path, ndmin=2, comments="#")
    if m.size == 0 or m.shape[1] < 3:
        return None, None
    t = m[:, 0]
    ref = m[:, 1]
    sig = m[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = sig / ref
    ok = np.isfinite(ratio) & np.isfinite(t)
    if not ok.any():
        return None, None
    return t[ok], ratio[ok]


def load_poly(coeff_path):
    import json
    with open(coeff_path, "r", encoding="utf-8") as f:
        js = json.load(f)
    deg = int(js.get("poly", 3))
    coef = js.get("coefficients", {})
    a = np.zeros(deg + 1)
    for k in range(deg + 1):
        key = "a%d" % k
        if key not in coef:
            sys.exit("[错误] %s 里没有系数 %s" % (coeff_path, key))
        a[k] = float(coef[key]["value"])
    return a, js


def poly_deriv(a, x):
    out = np.zeros_like(x)
    for k in range(1, a.size):
        out += k * a[k] * x ** (k - 1)
    return out


def poly_eval(a, x):
    out = np.zeros_like(x)
    for k in range(a.size):
        out += a[k] * x ** k
    return out


def load_x_range(curve_path):
    if not curve_path or not os.path.exists(curve_path):
        return None
    try:
        d = np.loadtxt(curve_path, comments="#", ndmin=2)
    except Exception:
        return None
    if d.size == 0:
        return None
    return float(d[:, 0].min()), float(d[:, 0].max())


def build_lut(a, x_lo, x_hi):
    xg = np.linspace(x_lo - LUT_MARGIN_NM, x_hi + LUT_MARGIN_NM, LUT_POINTS)
    ig = poly_eval(a, xg)
    if ig[0] > ig[-1]:
        ig, xg = ig[::-1], xg[::-1]
    return xg, ig


def invert_ratio(a, ratio, lut):
    xg, ig = lut
    x = np.interp(ratio, ig, xg)
    for _ in range(NEWTON_STEPS):
        f = poly_eval(a, x) - ratio
        df = poly_deriv(a, x)
        df = np.where(np.abs(df) < 1e-12, 1e-12, df)
        x = x - f / df
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="激光 100 Hz 信号 -> 20 Hz 位移，每 500 s 一个文件")
    ap.add_argument("--laser", default=_DEF_LASER, help="激光原始数据目录")
    ap.add_argument("--out", default=_DEF_OUT, help="位移输出目录")
    ap.add_argument("--coeff", default=_DEF_COEFF,
                    help="标定系数 json（默认用 10 s 那套）")
    ap.add_argument("--curve", default=None,
                    help="标定曲线 csv，用来取拟合 x 范围（默认按 coeff 同名找）")
    ap.add_argument("--rate", type=float, default=_DEF_RATE, help="输出采样率 Hz")
    ap.add_argument("--block-sec", type=float, default=_DEF_BLOCK,
                    help="每个文件多少秒")
    ap.add_argument("--year", type=int, default=_YEAR, help="数据年份")
    ap.add_argument("--pattern", default="*.txt", help="激光文件通配符")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写文件")
    a = ap.parse_args(argv)

    if not os.path.isdir(a.laser):
        sys.exit("[错误] 找不到激光目录 %s" % a.laser)
    if not os.path.exists(a.coeff):
        sys.exit("[错误] 找不到标定系数 %s\n"
                 "  先跑一次回归：python script/pipeline.py regress" % a.coeff)

    coeff_path = a.coeff
    curve_path = a.curve
    if curve_path is None:
        guess = coeff_path.replace("calib_coefficients", "calib_curve")
        guess = os.path.splitext(guess)[0] + ".csv"
        curve_path = guess if os.path.exists(guess) else None

    a_coef, js = load_poly(coeff_path)
    xr = load_x_range(curve_path)
    os.makedirs(a.out, exist_ok=True)

    print("=" * 72)
    print("激光 -> 位移")
    print("=" * 72)
    print("  激光目录 : %s" % a.laser)
    print("  标定系数 : %s  (poly=%d, F0=%s)"
          % (coeff_path, a_coef.size - 1, js.get("f0")))
    print("  f(x)     : " + " + ".join("%.8e*x^%d" % (a_coef[k], k)
                                      for k in range(a_coef.size)))
    if xr is not None:
        print("  拟合区间 : x = %.2f .. %.2f nm" % xr)
    else:
        print("  拟合区间 : (没找到曲线文件，按多项式本身单调区间处理)")
    print("  输出     : %s   %g Hz   每 %g s 一个文件"
          % (a.out, a.rate, a.block_sec))

    files = []
    for p in sorted(glob.glob(os.path.join(a.laser, a.pattern))):
        t0 = parse_start_time(p, a.year)
        if t0 is None:
            print("  [跳过] 文件名里没有 MMDD-HHMMSS: %s" % os.path.basename(p))
            continue
        files.append((t0, p))
    if not files:
        sys.exit("[错误] %s 里没有能识别的文件" % a.laser)
    files.sort()
    print("  文件数   : %d   %s .. %s"
          % (len(files), os.path.basename(files[0][1]),
             os.path.basename(files[-1][1])))

    lo, hi = (xr if xr is not None else (-1e4, 1e4))
    lut = build_lut(a_coef, lo, hi)
    if xr is not None:
        i_lo = float(poly_eval(a_coef, np.array([lo]))[0])
        i_hi = float(poly_eval(a_coef, np.array([hi]))[0])
        r_lo, r_hi = min(i_lo, i_hi), max(i_lo, i_hi)
    else:
        r_lo, r_hi = -np.inf, np.inf

    t_abs_parts, x_parts = [], []
    n_out_range = 0
    n_total = 0
    ratio_min, ratio_max = np.inf, -np.inf
    for t0, path in files:
        t, ratio = read_laser_file(path)
        if t is None:
            print("  [跳过] 读不出数据: %s" % os.path.basename(path))
            continue
        n_total += ratio.size
        ratio_min = min(ratio_min, float(ratio.min()))
        ratio_max = max(ratio_max, float(ratio.max()))
        n_out_range += int(np.count_nonzero((ratio < r_lo) | (ratio > r_hi)))
        x = invert_ratio(a_coef, ratio, lut)
        t_abs_parts.append(t0 + t)
        x_parts.append(x)

    t_abs = np.concatenate(t_abs_parts)
    x_all = np.concatenate(x_parts)
    order = np.argsort(t_abs, kind="stable")
    t_abs, x_all = t_abs[order], x_all[order]
    keep = np.concatenate([[True], np.diff(t_abs) > 1e-9])
    n_dup = int((~keep).sum())
    t_abs, x_all = t_abs[keep], x_all[keep]

    anchor = float(t_abs[0])
    print("")
    print("  锚点     : %s（第一条记录的第一个样本）"
          % datetime.fromtimestamp(anchor).strftime("%Y-%m-%d %H:%M:%S"))
    print("  原始样本 : %d（去重 %d）" % (t_abs.size, n_dup))
    print("  位移范围 : %.3f .. %.3f nm" % (x_all.min(), x_all.max()))

    slot = np.floor((t_abs - anchor) * a.rate + 1e-9).astype(np.int64)
    inside = slot >= 0
    slot, xv = slot[inside], x_all[inside]
    n_slots = int(slot.max()) + 1
    counts = np.bincount(slot, minlength=n_slots).astype(float)
    sums = np.bincount(slot, weights=xv, minlength=n_slots)
    x_avg = np.full(n_slots, np.nan)
    has = counts > 0
    x_avg[has] = sums[has] / counts[has]
    print("  %g Hz 槽位: %d（其中 %d 个没有数据）"
          % (a.rate, n_slots, int((~has).sum())))
    if n_total:
        frac = 100.0 * n_out_range / n_total
        print("  I 范围   : 实测 ratio %.6f .. %.6f   |   标定覆盖 %.6f .. %.6f"
              % (ratio_min, ratio_max, r_lo, r_hi))
        print("  反解校验 : 落在标定区间外的样本 %d / %d (%.2f%%)"
              % (n_out_range, n_total, frac))
        if frac > 5.0:
            print("  [注意] 外推比例偏高：100 Hz 单点噪声比 10 s 平均值大得多，")
            print("         落在拟合区间外是正常的；但若长期超过 ~10%，建议检查")
            print("         标定是否覆盖了完整的位移范围（换光路后要重新标定）。")

    per_block = int(round(a.block_sec * a.rate))
    n_blocks = int(np.ceil(n_slots / per_block))
    written, skipped, partial = 0, 0, 0
    print("")
    for b in range(n_blocks):
        i0 = b * per_block
        i1 = min(i0 + per_block, n_slots)
        seg = x_avg[i0:i1]
        if not np.isfinite(seg).any():
            skipped += 1
            continue
        n_bad = int((~np.isfinite(seg)).sum())
        if n_bad:
            partial += 1
        block_start = anchor + b * a.block_sec
        name = "%s.txt" % fmt_start(block_start)
        t_rel = np.arange(seg.size) / a.rate
        if a.dry_run:
            written += 1
            continue
        path = os.path.join(a.out, name)
        with open(path, "w", encoding="utf-8") as f:
            for k in range(seg.size):
                f.write("%.2f\t%s\n"
                        % (t_rel[k],
                           "nan" if not np.isfinite(seg[k]) else "%.6f" % seg[k]))
        written += 1

    print("=" * 72)
    print("完成：%s" % ("（dry-run，未写文件）" if a.dry_run else a.out))
    print("  写出文件 : %d 个（每个 %g s，最多 %d 行）"
          % (written, a.block_sec, per_block))
    if skipped:
        print("  全空跳过 : %d 个时段" % skipped)
    if partial:
        print("  含缺口   : %d 个文件里有 nan（缺口处写 nan）" % partial)
    print("  命名规则 : <MMDD-HHMMSS>.txt = 该段起始时刻，两列 t[s] x[nm]")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
