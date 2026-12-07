#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import os
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def setup_cjk():
    try:
        from matplotlib import font_manager, rcParams
    except ImportError:
        return
    have = {f.name for f in font_manager.fontManager.ttflist}
    for nm in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
               "Noto Sans CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
        if nm in have:
            rcParams["font.sans-serif"] = [nm] + list(
                rcParams["font.sans-serif"])
            break
    rcParams["axes.unicode_minus"] = False


def read_table(path):
    if not os.path.exists(path):
        sys.exit("[错误] 找不到 %s" % path)
    names, cols, rows = None, {}, []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if names is None:
                names = parts
                continue
            rows.append(parts)
    if not names or not rows:
        sys.exit("[错误] %s 里没有数据" % path)
    for i, nm in enumerate(names):
        vals = []
        for r in rows:
            if i >= len(r):
                vals.append(np.nan)
                continue
            try:
                vals.append(float(r[i]))
            except ValueError:
                vals.append(np.nan)
        cols[nm] = np.array(vals, float)
    t = cols.get("t_s")
    if t is None or not np.isfinite(t).any():
        sys.exit("[错误] %s 里没有可用的 t_s 列" % path)
    return names, cols, t


def hourly_stats(t, tide, grav, width):
    good = np.isfinite(t) & np.isfinite(tide) & np.isfinite(grav)
    t, tide, grav = t[good], tide[good], grav[good]
    if t.size == 0:
        return (np.array([]),) * 5
    b = np.floor((t - t[0]) / width).astype(np.int64)
    nb = int(b.max()) + 1
    cnt = np.bincount(b, minlength=nb).astype(float)
    st = np.bincount(b, weights=tide, minlength=nb)
    sg = np.bincount(b, weights=grav, minlength=nb)
    sg2 = np.bincount(b, weights=grav * grav, minlength=nb)
    has = cnt > 0
    tm = np.full(nb, np.nan)
    gm = np.full(nb, np.nan)
    gs = np.full(nb, np.nan)
    tm[has] = st[has] / cnt[has]
    gm[has] = sg[has] / cnt[has]
    var = np.full(nb, np.nan)
    var[has] = np.maximum(sg2[has] / cnt[has] - gm[has] ** 2, 0.0)
    gs[has] = np.sqrt(var[has])
    tc = (np.arange(nb) + 0.5) * width / 3600.0
    return tc[has], tm[has], gm[has], gs[has], cnt[has].astype(int)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    try:
        import pipeline_config as pc
        out_dir = pc.OUT_DIR
        d_tag = "100s"
        d_year = pc.YEAR
        time_fmt = str(pc.TIME_FORMAT)
    except Exception:
        out_dir = os.path.join(root, "pipeline_out")
        d_tag, d_year = "100s", 2026
        time_fmt = "%Y/%m/%d %H:%M:%S"

    ap = argparse.ArgumentParser(
        description="理论潮汐 vs 实测重力：整段比对 + 逐小时平均（只做 100 s）")
    ap.add_argument("--data", default=None,
                    help="逐点表，默认 pipeline_out/tide_series_ugal_%s.csv"
                         % d_tag)
    ap.add_argument("--out", default=out_dir)
    ap.add_argument("--tag", default=d_tag)
    ap.add_argument("--tide-col", default="tide_uGal",
                    help="理论潮汐用哪一列，默认 tide_uGal")
    ap.add_argument("--grav-col", default="G_regress_uGal",
                    help="重力用哪一列，默认 G_regress_uGal（重力仪的输出）。"
                         "想只看原始量可用 raw_G_dedrift_uGal / "
                         "raw_G_nodrift_uGal")
    ap.add_argument("--bin-sec", type=float, default=3600.0,
                    help="平均箱宽（秒），默认 3600 = 逐小时")
    ap.add_argument("--detrend", action="store_true",
                    help="比较前先各去掉一条线性趋势")
    ap.add_argument("--year", type=int, default=d_year)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    data = a.data or os.path.join(a.out, "tide_series_ugal_%s.csv" % a.tag)
    names, cols, t_s = read_table(data)
    for need in (a.tide_col, a.grav_col):
        if need not in cols:
            sys.exit("[错误] %s 里没有列 '%s'；可选：%s"
                     % (os.path.basename(data), need, ", ".join(names)))

    tide = cols[a.tide_col].copy()
    grav = cols[a.grav_col].copy()
    good = np.isfinite(t_s) & np.isfinite(tide) & np.isfinite(grav)
    n_bad = int((~good).sum())
    t_s, tide, grav = t_s[good], tide[good], grav[good]
    o = np.argsort(t_s)
    t_s, tide, grav = t_s[o], tide[o], grav[o]

    print("=" * 72)
    print("理论潮汐 vs 重力仪输出（逐 %.4g 分钟平均）"
          % (a.bin_sec / 60.0))
    print("=" * 72)
    print("数据     : %s" % os.path.basename(data))
    print("           共 %d 点%s" % (t_s.size,
          "，丢掉无效 %d 点" % n_bad if n_bad else ""))
    print("潮汐列   : %s" % a.tide_col)
    print("重力列   : %s   （重力仪输出）" % a.grav_col)
    t0 = datetime.fromtimestamp(float(t_s[0]))
    t1 = datetime.fromtimestamp(float(t_s[-1]))
    dt = np.diff(t_s)
    print("区间     : %s .. %s   （%.3f 天）"
          % (t0.strftime(time_fmt),
             t1.strftime(time_fmt),
             (t_s[-1] - t_s[0]) / 86400.0))
    if dt.size:
        print("采样间隔 : 中位 %.1f s" % float(np.median(dt)))

    if a.detrend:
        for arr in (tide, grav):
            k = np.isfinite(arr)
            if k.sum() > 2:
                arr[k] -= np.polyval(np.polyfit(t_s[k], arr[k], 1), t_s[k])
        print("           （已各去一条线性趋势）")

    tc, tide_h, grav_h, grav_sd, n_h = hourly_stats(
        t_s, tide, grav, a.bin_sec)
    r_full = corr(tide, grav)
    r_mean = corr(tide_h, grav_h)
    hours = (t_s - t_s[0]) / 3600.0
    tc_h = (tc - tc[0]) + hours[0] if tc.size else tc

    print("")
    print("相关系数 : 整段分辨率 r = %.4f" % r_full)
    print("           逐 %.4g min 平均 r = %.4f"
          % (a.bin_sec / 60.0, r_mean))
    lo = min(tide.min(), grav.min())
    hi = max(tide.max(), tide.max())
    rmse_raw = float(np.sqrt(np.nanmean((grav - tide) ** 2)))
    m = np.isfinite(tide_h) & np.isfinite(grav_h)
    rmse_mean = float(np.sqrt(np.nanmean((grav_h[m] - tide_h[m]) ** 2)))
    print("           RMS 差：整段 %.4g      平均后 %.4g（同单位）"
          % (rmse_raw, rmse_mean))

    if n_h.size:
        print("每箱点数 : 最少 %d，中位 %d，最多 %d"
              % (int(n_h.min()), int(np.median(n_h)), int(n_h.max())))

    print("\n不同平均尺度下的相关系数（参考）：")
    for sec, nm in ((0, "不平均"), (300, "5 min"), (600, "10 min"),
                    (1800, "30 min"), (3600, "1 h"), (3 * 3600, "3 h"),
                    (6 * 3600, "6 h")):
        if sec == 0:
            print("   %-8s r = %.4f" % (nm, r_full))
            continue
        _tc, th, gh, _sd, _n = hourly_stats(t_s, tide, grav, float(sec))
        print("   %-8s r = %.4f" % (nm, corr(th, gh)))

    out_csv = os.path.join(a.out, "hourly_mean_%s.csv" % a.tag)
    with open(out_csv, "w", encoding="utf-8") as fh:
        fh.write("# hourly (%.6g s) means of the 100 s regression series\n"
                 % a.bin_sec)
        fh.write("# tide_col=%s  grav_col=%s\n" % (a.tide_col, a.grav_col))
        fh.write("# r_full=%.6f  r_mean=%.6f\n" % (r_full, r_mean))
        fh.write("t_s,t_abs,t_hour_center,tide_mean_uGal,"
                 "grav_mean_uGal,grav_std_uGal,n_samples\n")
        for i in range(tc.size):
            ts = float(t_s[0] + tc[i] * 3600.0)
            fh.write("%.1f,%s,%.6f,%.8g,%.8g,%.8g,%d\n"
                     % (ts, datetime.fromtimestamp(ts).strftime(
                         time_fmt), tc[i], tide_h[i],
                        grav_h[i], grav_sd[i], int(n_h[i])))
    print("\n[√] %s" % out_csv)

    if a.no_figure:
        return 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_cjk()

    fig, ax = plt.subplots(2, 1, figsize=(12, 9), constrained_layout=True)
    c_tide, c_grav = "tab:blue", "tab:red"
    unit = "µGal" if a.tide_col.endswith("uGal") else ""

    ax[0].plot(hours, tide, color=c_tide, lw=1.4, label="理论潮汐")
    ax[0].plot(hours, grav, color=c_grav, lw=0.9, alpha=0.85, label="重力仪输出（回归后）")
    ax[0].set_title("整段分辨率对比：理论潮汐 vs 重力仪输出"
                    "（%d 点，中位间隔 %.0f s）"
                    % (t_s.size, float(np.median(dt)) if dt.size else 0))
    ax[0].set_xlabel("相对起始时间 / 小时")
    ax[0].set_ylabel("幅值 / %s" % unit)
    ax[0].grid(alpha=0.3)
    ax[0].legend(loc="upper right", ncol=2)

    ax[1].plot(hours, tide, color=c_tide, lw=1.0,
               label="理论潮汐（整段分辨率，不平均）")
    ax[1].plot(tc_h, grav_h, "o-", ms=4, lw=1.0, color=c_grav,
               label="重力仪输出：每 %.4g min 平均" % (a.bin_sec / 60.0))
    ax[1].fill_between(tc_h, grav_h - grav_sd, grav_h + grav_sd,
                       color=c_grav, alpha=0.15, lw=0,
                       label="±1σ（箱内散布）")
    ax[1].set_title("逐 %.4g min 平均的重力仪输出 vs 整段分辨率的理论潮汐"
                    % (a.bin_sec / 60.0))
    ax[1].set_xlabel("相对起始时间 / 小时")
    ax[1].set_ylabel("幅值 / %s" % unit)
    ax[1].grid(alpha=0.3)
    ax[1].legend(loc="upper right", ncol=1, fontsize=9)
    ax[1].text(0.01, 0.03,
               "Pearson r：整段 = %.4f   平均后 = %.4f"
               % (r_full, r_mean),
               transform=ax[1].transAxes, fontsize=9,
               bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))

    fig.suptitle("起始时刻 %s   %s"
                 % (t0.strftime(time_fmt),
                    os.path.basename(data)))
    png = os.path.join(a.out, "fig_hourly_compare_%s.png" % a.tag)
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print("[√] %s" % png)
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
