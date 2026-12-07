#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import dataloader as dl
import eqcatalog_global as cat
from seismo_tt import gc_deg, tp, ts, tsurf

try:
    import pipeline_config as pc
except Exception:
    pc = None


def cfg(name, default=None):
    return getattr(pc, name, default) if pc is not None else default


_WALL_FMTS = ("%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S",
              "%Y/%m/%d-%H:%M:%S", "%Y-%m-%d-%H:%M:%S",
              "%Y/%m/%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S",
              "%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M")


def wall_to_ep(dt):
    return dt.replace(tzinfo=cat.BJT).timestamp()


def ep_to_wall(ep):
    return datetime.fromtimestamp(ep, cat.BJT).replace(tzinfo=None)


def parse_wall(s):
    s = str(s).strip()
    for f in _WALL_FMTS:
        try:
            return datetime.strptime(s, f)
        except ValueError:
            pass
    return None


def wall_ep(s):
    dt = parse_wall(s)
    if dt is None:
        raise SystemExit("[错误] 认不出墙钟时间：%r" % s)
    return wall_to_ep(dt)


def fmt_wall(ep, with_date=True):
    dt = ep_to_wall(ep)
    return dt.strftime("%Y/%m/%d %H:%M:%S" if with_date else "%m-%d %H:%M:%S")


def data_span(path):
    if not os.path.exists(path):
        return None
    first = last = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            if not tokens:
                continue
            dt = parse_wall(tokens[0] if len(tokens) == 1
                            else tokens[0] + " " + tokens[1])
            if dt is None:
                dt = parse_wall(tokens[0])
            if dt is None:
                continue
            if first is None:
                first = dt
            last = dt
    if first is None:
        return None
    return wall_to_ep(first), wall_to_ep(last)


def laser_span(folder, year):
    if not folder or not os.path.isdir(folder):
        return None
    lo = hi = None
    for p in glob.glob(os.path.join(folder, "*.txt")):
        m = re.search(r"(\d{4})-(\d{6})", os.path.basename(p))
        if not m:
            continue
        try:
            dt = datetime.strptime("%04d%s" % (year, m.group(1) + m.group(2)),
                                   "%Y%m%d%H%M%S")
        except ValueError:
            continue
        ep = wall_to_ep(dt)
        lo = ep if lo is None else min(lo, ep)
        hi = ep if hi is None else max(hi, ep)
    if lo is None:
        return None
    return lo, hi + 400.0


def read_band_power(path):
    if not os.path.exists(path):
        raise SystemExit(
            "[错误] 找不到 %s\n"
            "        先跑一次数据体检（菜单 [5] asd 的第一步，或直接\n"
            "        python script/qc_raw_a.py --source laser --out <ASD_DIR>）"
            % path)
    t, power, ratio, flag = [], [], [], []
    header = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                header.append(line.rstrip("\n"))
                continue
            parts = line.strip().split(",")
            if len(parts) < 5 or parts[0].lower() == "t_s":
                continue
            try:
                t.append(wall_ep(parts[1]))
                power.append(float(parts[2]))
                ratio.append(float(parts[3]))
                flag.append(int(float(parts[4])))
            except (ValueError, IndexError):
                continue
    if not t:
        raise SystemExit("[错误] %s 里没有数据行" % path)
    return dict(t=np.array(t), power=np.array(power), ratio=np.array(ratio),
                flag=np.array(flag, dtype=bool), header=header,
                raw_t_abs=None)


def peaks_from_band_power(bp, threshold=None, min_hours=0.5, block_sec=400.0):
    ratio = bp["ratio"]
    sel = (ratio > threshold) if threshold else bp["flag"]
    idx = np.flatnonzero(sel)
    runs = []
    for i in idx:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    half = block_sec / 2.0
    keep, drop = [], []
    for r in runs:
        t0, t1 = bp["t"][r[0]] - half, bp["t"][r[-1]] + half
        k_max = r[int(np.argmax(bp["power"][r]))]
        pk = dict(i0=r[0], i1=r[-1], n=len(r), t0=t0, t1=t1,
                  dur_h=(t1 - t0) / 3600.0,
                  ratio_max=float(ratio[k_max]),
                  power_max=float(bp["power"][k_max]),
                  i_max=int(k_max), t_max=float(bp["t"][k_max]),
                  events=[], main=None)
        (keep if pk["dur_h"] >= min_hours else drop).append(pk)
    keep.sort(key=lambda p: p["t0"])
    for i, pk in enumerate(keep, 1):
        pk["no"] = i
    return keep, drop


def event_geometry(e, station, vsurf):
    d = gc_deg(station[0], station[1], e.lat, e.lon)
    return d, e.t + tp(d), e.t + ts(d), e.t + tsurf(d, vsurf)


def event_window(e, station, vsurf, before, coda):
    d, tP, tS, tR = event_geometry(e, station, vsurf)
    return d, tP, tS, tR, e.t - before, max(tP, tS, tR) + coda


def periods(groups, gap=600.0):
    out = []
    for a, b in sorted(groups):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def load_psd(npz_path, band_power_csv, block_sec, laser_dir, year,
             out_rate, rate_in, coeff, curve):
    psd = None
    if npz_path and os.path.exists(npz_path):
        try:
            z = np.load(npz_path)
            f = z["f"].astype(float)
            psd = z["psd"]
            print("  PSD 来源 : %s（%d 块 x %d 频点）"
                  % (os.path.basename(npz_path), psd.shape[0], psd.shape[1]))
        except Exception as exc:
            print("  [警告] 读 %s 失败：%s，改从 laser 现算" % (npz_path, exc))
            psd = None
    if psd is None:
        import qc_raw_a as qc
        print("  PSD 来源 : 从 laser/ 现算（没有缓存）")
        _t, bp, psd, _xm, _k, f, _tt, _vv = qc.band_power_from_laser(
            laser_dir, coeff, curve, year, qc_band_of(band_power_csv),
            block=block_sec, out_rate=out_rate, rate_in=rate_in)
    n_csv = sum(1 for _ in csv_data_rows(band_power_csv))
    if psd.shape[0] != n_csv:
        raise SystemExit(
            "[错误] PSD 有 %d 块，但 qc_band_power.csv 有 %d 行，对不上。\n"
            "        多半是两次运行的设置不同（--block / laser 目录 / --hours）。\n"
            "        重新跑一次 qc_raw_a.py 让它俩配成一对。"
            % (psd.shape[0], n_csv))
    return np.asarray(f, dtype=float), np.asarray(psd, dtype=np.float32)


def csv_data_rows(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.strip().split(",")
            if len(parts) >= 5 and parts[0].lower() != "t_s":
                yield parts


def qc_band_of(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.search(r"band\s*=\s*([\d.eE+-]+)\s*\.\.\s*([\d.eE+-]+)",
                          line)
            if m:
                return (float(m.group(1)), float(m.group(2)))
    return tuple(cfg("QC_BAND", (0.03, 0.08)))


def setup_cjk(plt):
    from matplotlib import font_manager
    for nm in ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
               "WenQuanYi Micro Hei", "Microsoft YaHei", "SimSun", "SimHei"]:
        if nm in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [nm] + \
                plt.rcParams["font.sans-serif"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True,
                         "grid.alpha": 0.3})


def logbin_psd(f, psd, nbin=200, fmin=None):
    m = np.isfinite(psd) & (psd > 0) & (f > 0)
    f, psd = f[m], psd[m]
    if f.size < 4:
        return f, np.sqrt(psd)
    lo = fmin if (fmin and fmin > 0) else f[0]
    edges = np.logspace(np.log10(lo), np.log10(f[-1]), nbin + 1)
    idx = np.digitize(f, edges) - 1
    fc, yc = [], []
    for k in range(nbin):
        s = idx == k
        if not s.any():
            continue
        fc.append(float(np.sqrt(f[s].min() * f[s].max())))
        yc.append(float(np.sqrt(psd[s].mean())))
    return np.array(fc), np.array(yc)


def draw_event(plt, path, f, asd_ref, asd_avg, asd_worst, band, info,
               plot_bins=200):
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    m = (f > 0) & np.isfinite(asd_ref) & np.isfinite(asd_avg) \
        & np.isfinite(asd_worst)
    fb, rb = logbin_psd(f, np.asarray(asd_ref, float) ** 2, plot_bins)
    _f, ab = logbin_psd(f, np.asarray(asd_avg, float) ** 2, plot_bins)
    _f, wb = logbin_psd(f, np.asarray(asd_worst, float) ** 2, plot_bins)
    ax.loglog(f[m], asd_worst[m], "-", lw=0.5, color="#d62728", alpha=0.30)
    ax.loglog(fb, rb, "-", lw=1.1, color="#888888",
              label="参考（全段未剔除块）")
    ax.loglog(fb, ab, "-", lw=2.2, color="#1f6fb4",
              label="峰值窗内平均")
    ax.loglog(fb, wb, "-", lw=1.2, color="#d62728",
              label="峰值极大值那一块（最异常）")
    ax.axvspan(band[0], band[1], color="#d62728", alpha=0.10, lw=0)
    for x in band:
        ax.axvline(x, color="#d62728", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("ASD / (µGal/√Hz)")
    ax.set_title(info["title"], fontsize=11)
    ax.legend(fontsize=9, loc="lower left")
    ax.text(0.99, 0.02, "细红线 = 最异常块的原始谱\n粗线 = 对数分箱平均（%d 箱）"
            % plot_bins, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def draw_overall(plt, path, f, asd_ref, asd_pool, asd_each, band, info,
                 plot_bins=200):
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    m = (f > 0) & np.isfinite(asd_ref) & np.isfinite(asd_pool)
    fb, rb = logbin_psd(f, np.asarray(asd_ref, float) ** 2, plot_bins)
    _f, pb = logbin_psd(f, np.asarray(asd_pool, float) ** 2, plot_bins)
    _f, eb = logbin_psd(f, np.asarray(asd_each, float) ** 2, plot_bins)
    ax.loglog(fb, rb, "-", lw=1.2, color="#888888",
              label="参考（全段未剔除块）")
    ax.loglog(fb, eb, "-", lw=1.0, color="#f0a060",
              label="异常块：各峰值等权平均（对照）")
    ax.loglog(fb, pb, "-", lw=2.4, color="#1f6fb4",
              label="异常块：全部合起来算的 ASD")
    ax.axvspan(band[0], band[1], color="#d62728", alpha=0.10, lw=0)
    for x in band:
        ax.axvline(x, color="#d62728", ls=":", lw=1.0, alpha=0.7)
    sel = (f >= band[0]) & (f <= band[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = float(np.nanmedian(asd_pool[sel] / asd_ref[sel]))
        amp_e = float(np.nanmedian(asd_each[sel] / asd_ref[sel]))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("ASD / (µGal/√Hz)")
    ax.set_title(info["title"], fontsize=11)
    ax.legend(fontsize=9, loc="lower left")
    ax.text(0.99, 0.02,
            "%d 个峰值、共 %d 块 400 s 全部合起来（每块权重 1）\n"
            "%.3g-%.3g Hz 内平均放大 %.2f x（等权对照 %.2f x）"
            % (info["n_peaks"], info["n_blocks"], band[0], band[1], amp, amp_e),
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return amp, amp_e


def write_summary(out_dir, rows, info):
    stxt = os.path.join(out_dir, "earthquake_summary.txt")
    with open(stxt, "w", encoding="utf-8") as fh:
        fh.write("重力仪频带异常 × 地震目录\n")
        fh.write("=" * 60 + "\n")
        fh.write("台站          = %.2f, %.2f\n" % info["station"])
        fh.write("数据时段      = %s .. %s (%.2f d)\n"
                 % (fmt_wall(info["span"][0]), fmt_wall(info["span"][1]),
                    (info["span"][1] - info["span"][0]) / 86400.0))
        fh.write("判据频带      = %.4g - %.4g Hz\n" % info["band"])
        fh.write("分块          = %.0f s，块间不重叠（同 qc_raw_a.py）\n"
                 % info["block_sec"])
        fh.write("异常阈值      = %s\n" % info["threshold"])
        fh.write("事件窗        = [发震 - %.0f s, 最后震相 + %.0f s]，"
                 "面波群速度 %.2f km/s\n"
                 % (info["before"], info["coda"], info["vsurf"]))
        fh.write("目录          = %d 条（%s）\n"
                 % (info["n_ev"], info["catalog"]))
        fh.write("异常峰值      = %d 段 >= %.2f h，另有 %d 段更短\n"
                 % (info["n_peaks"], info["min_dur"], info["n_dropped"]))
        fh.write("落在数据时段内的目录事件 = %d 条\n" % info["n_geom"])
        fh.write("异常峰值里有地震对应的     = %d 个（共 %d 个事件）\n"
                 % (info["n_matched"], info.get("n_events", 0)))
        fh.write("出了图的峰值               = %d 个%s\n"
                 % (len(rows), "（--list-only，没跑 ASD）"
                    if info.get("list_only") else ""))
        if rows or info.get("peaks"):
            fh.write("\n逐个异常峰值：这一段的异常是哪些地震造成的。\n")
            fh.write("  [峰值] 起止  块数  关联地震数  ASD 平均/最异常倍数\n"
                     "    下面每行一条地震：发震时刻、震级、地点"
                     "（按震级由大到小，第一条就是主事件）\n\n")
            done = {r["no"]: r for r in rows}
            for pk in info.get("peaks", []):
                r = done.get(pk["no"])
                fh.write("  [%2d] %s .. %s  %d 块  %d 条地震 ASD %s\n"
                         % (pk["no"], fmt_wall(pk["t0"]),
                            fmt_wall(pk["t1"], False), pk["n"],
                            len(pk["events"]),
                            ("%.2f x / %.2f x" % (r["amp"], r["ampw"]))
                            if r else "（无对应事件，未出图）"))
                for it in pk["events"]:
                    e = it["g"]["e"]
                    fh.write("\t%s  M%s  %s\n"
                             % (fmt_wall(e.t),
                                "%.1f" % e.mag if e.mag is not None else "?",
                                e.place))
    return stxt


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="重力仪频带异常 × 地震目录 -> 逐地震 ASD",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default=None,
                    help="build 结果，用来取数据覆盖时段（默认 data/data_100s.txt）")
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 <ASD_DIR>/earthquake）")
    ap.add_argument("--asd-subdir", default=None,
                    help="逐峰值的 earthquakeN.png/.csv 放进这个子目录"
                         "（默认 EQ_ASD_SUBDIR = earthquake_asd）；"
                         '给 "." 就是直接放在 --out 下')
    ap.add_argument("--qc", default=None,
                    help="qc_band_power.csv（默认 <ASD_DIR>/qc_band_power.csv）")
    ap.add_argument("--psd", default=None,
                    help="逐块 PSD 缓存 npz（默认 <ASD_DIR>/qc_psd_blocks.npz）")
    ap.add_argument("--laser", default=None, help="laser/ 目录（没缓存时要重算）")
    ap.add_argument("--coeff", default=None, help="标定系数 json")
    ap.add_argument("--curve", default=None, help="标定曲线 csv")
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--station", default=None, help="台站 纬度,经度")
    ap.add_argument("--catalog", default=None,
                    help="目录 CSV；给了就直接读，不联网（自动缓存到这个文件）")
    ap.add_argument("--offline", action="store_true", help="完全不联网")
    ap.add_argument("--refresh", action="store_true", help="忽略缓存重抓目录")
    ap.add_argument("--min-mag", type=float, default=None, help="全球目录震级下限")
    ap.add_argument("--sources", default="usgs,cenc")
    ap.add_argument("--threshold", type=float, default=None,
                    help="覆盖 qc_band_power.csv 里的 flag：ratio > 这个值算异常")
    ap.add_argument("--min-duration-h", type=float, default=None,
                    help="异常段合并后短于这个小时数的只列进对照表，不出图")
    ap.add_argument("--before", type=float, default=None,
                    help="事件窗前留多少秒")
    ap.add_argument("--coda", type=float, default=None,
                    help="最后一个震相之后再留多少秒")
    ap.add_argument("--vsurf", type=float, default=None,
                    help="20 s 面波群速度 km/s")
    ap.add_argument("--span-source", default="auto",
                    choices=("auto", "data", "laser", "qc"),
                    help="用谁定数据覆盖时段")
    ap.add_argument("--max-peaks", "--max-events", dest="max_peaks",
                    type=int, default=None,
                    help="最多给多少个异常峰值出图（默认 EQ_MAX_PEAKS）")
    ap.add_argument("--plot-bins", type=int, default=200,
                    help="图上对数分箱的箱数（只影响画图）")
    ap.add_argument("--peak-plots", dest="peak_plots", action="store_true",
                    default=True,
                    help="每个异常峰值各出一张 earthquakeN.png（默认开）")
    ap.add_argument("--no-peak-plots", dest="peak_plots", action="store_false",
                    help="只出 earthquake_all.png 总图，不出逐峰值的图"
                         "（earthquakeN.csv 照旧写）")
    ap.add_argument("--list-only", action="store_true",
                    help="只出对照表，不算 ASD、不画图")
    a = ap.parse_args(argv)

    root = os.environ.get("TIDE_ROOT") or (
        os.path.dirname(HERE) if pc is None else pc.ROOT)
    asd_dir = cfg("ASD_DIR", os.path.join(root, "pipeline_out", "ASD"))
    out_dir = a.out or cfg("EQ_DIR", os.path.join(asd_dir, "earthquake"))
    sub = (a.asd_subdir if a.asd_subdir is not None
           else cfg("EQ_ASD_SUBDIR", "earthquake_asd"))
    asd_out = out_dir if sub in ("", ".") else os.path.join(out_dir, sub)
    data_path = a.data or os.path.join(cfg("DATA_DIR",
                                  os.path.join(root, "data")), "data_100s.txt")
    qc_path = a.qc or os.path.join(asd_dir, "qc_band_power.csv")
    psd_path = a.psd or os.path.join(asd_dir, "qc_psd_blocks.npz")
    laser_dir = a.laser or cfg("LASER_DIR", os.path.join(root, "laser"))
    year = a.year if a.year is not None else cfg("YEAR", None)
    station = a.station or cfg("EQ_STATION", (32.06, 118.80))
    if isinstance(station, str):
        station = tuple(float(x) for x in station.replace("，", ",").split(","))
    min_mag = a.min_mag if a.min_mag is not None else cfg("EQ_MIN_MAG", 5.0)
    min_dur = (a.min_duration_h if a.min_duration_h is not None
               else cfg("QC_MIN_DURATION_H", 0.5))
    before = a.before if a.before is not None else cfg("EQ_BEFORE_SEC", 300.0)
    coda = a.coda if a.coda is not None else cfg("EQ_CODA_SEC", 900.0)
    vsurf = a.vsurf if a.vsurf is not None else cfg("EQ_VSURF_KM_S", 3.20)
    block_sec = cfg("QC_BLOCK_SEC", 400.0)
    max_plots = (a.max_peaks if a.max_peaks is not None
                 else int(cfg("EQ_MAX_PEAKS",
                              cfg("EQ_MAX_EVENTS", 30))))
    out_rate = cfg("QC_OUT_RATE", 20.0)
    rate_in = cfg("QC_RATE_IN", 100.0)
    catalog_csv = a.catalog or os.path.join(
        out_dir, cfg("EQ_CATALOG_CACHE", "catalog.csv"))

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(asd_out, exist_ok=True)
    print("=" * 76)
    print("重力仪频带异常 × 地震目录")
    print("=" * 76)
    print("  台站     : %.2f°N %.2f°E" % (station[0], station[1]))
    print("  输出目录 : %s" % out_dir)

    bp = read_band_power(qc_path)
    sp_data = data_span(data_path)
    sp_laser = laser_span(laser_dir, year) if year else None
    half = block_sec / 2.0
    sp_qc = (float(bp["t"][0]) - half, float(bp["t"][-1]) + half)

    print("\n[1] 数据覆盖时段")
    for nm, sp in (("data (build 结果)", sp_data),
                   ("laser (原始记录)", sp_laser),
                   ("qc_band_power", sp_qc)):
        print("  %-18s %s" % (nm, "缺" if sp is None
                              else "%s .. %s  (%.2f d)"
                              % (fmt_wall(sp[0]), fmt_wall(sp[1]),
                                 (sp[1] - sp[0]) / 86400.0)))
    pick = a.span_source
    if pick == "auto":
        base = [s for s in (sp_qc, sp_laser) if s is not None]
        span = (max(s[0] for s in base), min(s[1] for s in base)) if base \
            else sp_data
    else:
        span = {"data": sp_data, "laser": sp_laser, "qc": sp_qc}[pick]
    if span is None:
        raise SystemExit("[错误] 定不出数据覆盖时段")
    if span[1] <= span[0]:
        raise SystemExit("[错误] 数据覆盖时段为空（几个来源没有交集）")
    print("  -> 用 %s：%s .. %s  (%.2f d, %.1f h)"
          % (pick, fmt_wall(span[0]), fmt_wall(span[1]),
             (span[1] - span[0]) / 86400.0, (span[1] - span[0]) / 3600.0))
    if sp_data is not None and pick != "data":
        d = abs((sp_data[1] - sp_data[0]) - (span[1] - span[0]))
        if d > 3600.0:
            print("     [注意] build 结果 (data_100s.txt) 比这个时段短 "
                  "%.1f h —— TRUNCATE_AT_FIRST_GAP=True 会在第一个缺口"
                  "处截断。地震研究用 laser/ASD 的覆盖，不受它限制；"
                  "要用 build 的时段就加 --span-source data。"
                  % (d / 3600.0))

    print("\n[2] 地震目录（USGS M>=%.1f + CENC）" % min_mag)
    lo_utc = (ep_to_wall(span[0]) - timedelta(hours=8) - timedelta(days=1))
    hi_utc = (ep_to_wall(span[1]) - timedelta(hours=8) + timedelta(days=1))
    ev = cat.load_catalog(lo_utc.strftime("%Y-%m-%d %H:%M:%S"),
                          hi_utc.strftime("%Y-%m-%d %H:%M:%S"),
                          min_mag,
                          sources=tuple(s.strip() for s in a.sources.split(",")
                                        if s.strip()),
                          cache=catalog_csv, offline=a.offline,
                          refresh=a.refresh)
    if not ev:
        raise SystemExit("[错误] 目录是空的（没网？加 --offline 用缓存？）")
    print("  %d 条事件" % len(ev))

    band = tuple(cfg("QC_BAND", (0.03, 0.08)))
    peaks, dropped = peaks_from_band_power(bp, a.threshold, min_dur, block_sec)
    print("\n[3] 异常峰值（%.4g-%.4g Hz 频带能量超中位 %.1f 倍，相邻块合并）"
          % (band[0], band[1],
             a.threshold if a.threshold else cfg("QC_THRESHOLD", 3.0)))
    print("  合并后 %d 段：%d 段时长 >= %.2f h（当作要处理的异常），"
          "%d 段更短" % (len(peaks) + len(dropped), len(peaks), min_dur,
                        len(dropped)))

    geom = []
    for e in ev:
        d, tP, tS, tR, w0, w1 = event_window(e, station, vsurf, before, coda)
        if w1 < span[0] or w0 > span[1]:
            continue
        geom.append(dict(e=e, d=d, tP=tP, tS=tS, tR=tR, w0=w0, w1=w1,
                         peaks=[], win_only=[]))

    def arrivals_of(g):
        return (("P", g["tP"]), ("S", g["tS"]), ("R20", g["tR"]))

    for pk in peaks + dropped:
        pk["events"] = []
        for g in geom:
            inside = [(nm, tt) for nm, tt in arrivals_of(g)
                      if pk["t0"] <= tt <= pk["t1"]]
            if inside:
                g["peaks"].append(pk)
                pk["events"].append(dict(g=g, inside=inside,
                                         off_min=min(
                                             abs(tt - pk["t_max"])
                                             for _nm, tt in inside) / 60.0,
                                         role=""))
            elif overlap(g["w0"], g["w1"], pk["t0"], pk["t1"]) > 0:
                g["win_only"].append(pk)
        for it in pk["events"]:
            it["off_r20"] = abs(it["g"]["tR"] - pk["t_max"]) / 60.0
        pk["events"].sort(key=lambda it: (0.0 - (it["g"]["e"].mag
                                                 if it["g"]["e"].mag is not None
                                                 else float("-inf")),
                                          it["off_r20"], it["off_min"]))
        pk["main"] = pk["events"][0] if pk["events"] else None
        if pk["main"] is None:
            pk["main_rule"] = ""
        else:
            mags = [it["g"]["e"].mag for it in pk["events"]]
            top = mags[0]
            tie = sum(1 for m in mags if m == top)
            pk["main_rule"] = ("震级最大" if tie == 1
                               else "震级最大（并列，取 R20 最近）")

    keep_matched = [pk for pk in peaks if pk["events"]]
    print("  目录里落在数据时段内的事件 %d 条" % len(geom))
    print("  有 P/S/R20 到时落在某个异常峰值内的              %d 条"
          % sum(1 for g in geom if any(p in peaks for p in g["peaks"])))
    print("  只有事件窗重叠、到时并没落进峰值的              %d 条"
          % sum(1 for g in geom if g["win_only"]))
    print("  %d/%d 个异常峰值有地震对应" % (len(keep_matched), len(peaks)))

    mtxt = os.path.join(out_dir, "earthquake_match.txt")
    with open(mtxt, "w", encoding="utf-8") as fh:
        fh.write("# 异常峰值 <-> 地震目录。时间为北京时间。\n")
        fh.write("# 判据：某个 P / S / 20 s 面波到时落在峰值窗内，才算关联。\n")
        fh.write("# 主事件 = 到时离峰值极大值最近的那条。\n")
        fh.write("# off = 该到时相对峰值极大值的分钟数（负=早于极大值）。\n\n")
        for i, pk in enumerate(peaks + dropped, 1):
            tag = "峰值%d" % i
            flag = "" if pk in peaks else "  [太短，不算异常]"
            fh.write("[%s] %s .. %s   (%.1f min)\n" % (
                tag, fmt_wall(pk["t0"]), fmt_wall(pk["t1"]),
                pk["dur_h"] * 60.0))
            fh.write("        极大值 %.1f x 中位 @ %s%s\n"
                     % (pk["ratio_max"], fmt_wall(pk["t_max"]), flag))
            if not pk["events"]:
                fh.write("    !! 目录里没有到时落在这一段里的事件\n\n")
            for it in pk["events"]:
                g = it["g"]
                e = g["e"]
                near, ntt = min(it["inside"],
                                key=lambda x: abs(x[1] - pk["t_max"]))
                fh.write("    %s %-22s M%-4s Δ%5.1f°  %s %s  (%+.1f min)"
                         "  %s\n"
                         % ("★主" if it is pk["main"] else "   ",
                            fmt_wall(e.t),
                            ("%.1f" % e.mag) if e.mag is not None else "?",
                            g["d"], near, fmt_wall(ntt, False),
                            (ntt - pk["t_max"]) / 60.0, e.place[:36]))
            if pk["events"]:
                fh.write("\n")
            wo = sorted((g for g in geom if pk in g["win_only"]),
                        key=lambda g: g["e"].t)
            if wo:
                fh.write("    （只是事件窗重叠、到时没落进峰值：%s）\n\n"
                         % "; ".join("%s M%s" % (fmt_wall(g["e"].t, False),
                                                 "%.1f" % g["e"].mag
                                                 if g["e"].mag is not None
                                                 else "?")
                                     for g in wo))
    print("  对照表   : %s" % mtxt)

    pkcsv = os.path.join(out_dir, "earthquake_peaks.csv")
    with open(pkcsv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["peak_no", "start_bjt", "end_bjt", "dur_h",
                    "max_bjt", "ratio_max", "power_max", "n_blocks",
                    "n_events", "main_bjt", "main_mag", "main_delta_deg",
                    "main_phase", "main_arrival_bjt", "main_off_min",
                    "main_R20_off_min", "main_rule",
                    "main_place", "asd_amp_avg", "asd_amp_worst"])
        for i, pk in enumerate(peaks, 1):
            it = pk["main"]
            if it:
                g = it["g"]
                e = g["e"]
                near, ntt = min(it["inside"],
                                key=lambda x: abs(x[1] - pk["t_max"]))
                w.writerow([i, fmt_wall(pk["t0"]), fmt_wall(pk["t1"]),
                            "%.2f" % pk["dur_h"], fmt_wall(pk["t_max"]),
                            "%.1f" % pk["ratio_max"], "%.6g" % pk["power_max"],
                            pk["n"], len(pk["events"]), fmt_wall(e.t),
                            "" if e.mag is None else e.mag,
                            "%.2f" % g["d"], near, fmt_wall(ntt),
                            "%.1f" % ((ntt - pk["t_max"]) / 60.0),
                            "%.1f" % it["off_r20"], pk["main_rule"],
                            e.place, "", ""])
            else:
                w.writerow([i, fmt_wall(pk["t0"]), fmt_wall(pk["t1"]),
                            "%.2f" % pk["dur_h"], fmt_wall(pk["t_max"]),
                            "%.1f" % pk["ratio_max"], "%.6g" % pk["power_max"],
                            pk["n"], 0, "", "", "", "", "", "", "", "",
                            "", ""])
    print("  峰值表   : %s" % pkcsv)

    evcsv = os.path.join(out_dir, "earthquake_events.csv")
    with open(evcsv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["peak_no", "role", "bjt_origin", "mag", "lat", "lon",
                    "depth_km", "delta_deg", "P_bjt", "S_bjt", "R20_bjt",
                    "win_start_bjt", "win_end_bjt", "win_h",
                    "off_to_peak_max_min", "R20_off_to_peak_max_min",
                    "peak_start_bjt", "peak_max_bjt",
                    "peak_ratio_max", "source", "place"])
        for i, pk in enumerate(peaks, 1):
            for it in pk["events"]:
                g = it["g"]
                e = g["e"]
                w.writerow([i, it["role"] or ("主事件" if it is pk["main"]
                                              else "到时在峰内"),
                            fmt_wall(e.t),
                            "" if e.mag is None else e.mag, e.lat, e.lon,
                            e.depth, "%.2f" % g["d"], fmt_wall(g["tP"]),
                            fmt_wall(g["tS"]), fmt_wall(g["tR"]),
                            fmt_wall(g["w0"]), fmt_wall(g["w1"]),
                            "%.3f" % ((g["w1"] - g["w0"]) / 3600.0),
                            "%.1f" % it["off_min"],
                            "%.1f" % it["off_r20"], fmt_wall(pk["t0"]),
                            fmt_wall(pk["t_max"]), "%.1f" % pk["ratio_max"],
                            e.source, e.place])
    print("  事件表   : %s（%d 条事件，按 peak_no 归组）"
          % (evcsv, sum(len(pk["events"]) for pk in peaks)))

    info = dict(station=station, span=span, band=band, block_sec=block_sec,
                threshold=(("ratio > %.2f" % a.threshold) if a.threshold
                           else "%.1f（用文件里的 flag）"
                           % cfg("QC_THRESHOLD", 3.0)),
                before=before, coda=coda, vsurf=vsurf,
                n_ev=len(ev), catalog=catalog_csv, n_peaks=len(peaks),
                min_dur=min_dur, n_dropped=len(dropped), n_geom=len(geom),
                n_matched=len(keep_matched), list_only=a.list_only,
                n_events=sum(len(pk["events"]) for pk in peaks),
                peaks=peaks)

    if a.list_only:
        print("  小结     : %s（没有跑 ASD）"
              % write_summary(out_dir, [], info))
        return 0
    if not keep_matched:
        print("\n没有事件落在异常峰值里，不出图。")
        print("  小结     : %s" % write_summary(out_dir, [], info))
        return 0

    def _pick(explicit, name, *dirs):
        if explicit:
            return explicit
        for d in dirs:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
        return os.path.join(dirs[0], name)

    out_root = cfg("OUT_DIR", os.path.join(root, "pipeline_out"))
    coeff = _pick(a.coeff, "calib_coefficients_100s.json", asd_dir, out_root)
    curve = _pick(a.curve, "calib_curve_100s.csv", asd_dir, out_root)
    f, psd = load_psd(psd_path, qc_path, block_sec, laser_dir, year,
                      out_rate, rate_in, coeff, curve)
    bt = bp["t"]
    ok_blocks = ~bp["flag"]
    ref = np.sqrt(np.median(psd[ok_blocks], axis=0)) if ok_blocks.any() \
        else np.sqrt(np.median(psd, axis=0))
    sel_band = (f >= band[0]) & (f <= band[1])
    bp_med_all = float(np.median(bp["power"]))

    figlist = keep_matched[:max_plots]
    if len(keep_matched) > max_plots:
        print("\n  [注意] 有 %d 个峰值有地震对应，只给前 %d 个出图"
              "（--max-peaks 可改）" % (len(keep_matched), max_plots))

    print("\n[5] 逐个异常峰值算 ASD（%d 个）" % len(figlist))
    _stale = re.compile(r"^earthquake(\d+|_all)\.(png|csv)$")
    for _d in {out_dir, asd_out}:
        for name in os.listdir(_d):
            if _stale.match(name):
                try:
                    os.remove(os.path.join(_d, name))
                except OSError:
                    pass
    rows = []
    per_peak_avg = []
    pool_sum = None
    pool_n = 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_cjk(plt)

    for pk in figlist:
        i = pk["no"]
        m = ((bt >= pk["t0"] - 1e-6) & (bt <= pk["t1"] + 1e-6)
             & (np.arange(bt.size) >= pk["i0"])
             & (np.arange(bt.size) <= pk["i1"]))
        if not m.any():
            print("  [%2d] %s —— 峰值窗内没有块，跳过" % (i, fmt_wall(pk["t0"])))
            continue
        psd_w = psd[m]
        bpow_w = bp["power"][m]
        k_max = int(np.argmax(bpow_w))
        asd_avg = np.sqrt(np.median(psd_w, axis=0))
        asd_worst = np.sqrt(psd_w[k_max])
        bp_worst = float(bpow_w[k_max])
        assert np.isclose(bp_worst, pk["power_max"], rtol=1e-6), \
            (bp_worst, pk["power_max"])
        main = pk["main"]
        with np.errstate(divide="ignore", invalid="ignore"):
            amp = float(np.nanmedian(asd_avg[sel_band] / ref[sel_band]))
            ampw = float(np.nanmedian(asd_worst[sel_band] / ref[sel_band]))

        cpath = os.path.join(asd_out, "earthquake%d.csv" % i)
        with open(cpath, "w", encoding="utf-8") as fh:
            fh.write("# earthquake%d —— 一个异常峰值（不是一场地震）\n" % i)
            fh.write("# peak_window_bjt = %s .. %s  (%.2f h, %d 块)\n"
                     % (fmt_wall(pk["t0"]), fmt_wall(pk["t1"]), pk["dur_h"],
                        pk["n"]))
            fh.write("# peak_max_bjt    = %s\n" % fmt_wall(pk["t_max"]))
            fh.write("# peak_max_power  = %.6g uGal^2  (中位 %.6g, %.1f x)\n"
                     % (pk["power_max"], bp_med_all,
                        pk["power_max"] / bp_med_all if bp_med_all else np.nan))
            if main:
                g = main["g"]
                e = g["e"]
                near, ntt = min(main["inside"],
                                key=lambda x: abs(x[1] - pk["t_max"]))
                fh.write("# main_event_bjt  = %s  (M%s, Δ%.2f°)\n"
                         % (fmt_wall(e.t),
                            "%.1f" % e.mag if e.mag is not None else "?", g["d"]))
                fh.write("# main_place      = %s\n" % e.place)
                fh.write("# main_arrival    = %s %s  (峰值极大值 %+.1f min)\n"
                         % (near, fmt_wall(ntt), (ntt - pk["t_max"]) / 60.0))
                fh.write("# P/S/R20 bjt     = %s / %s / %s\n"
                         % (fmt_wall(g["tP"], False), fmt_wall(g["tS"], False),
                            fmt_wall(g["tR"], False)))
            else:
                fh.write("# main_event_bjt  = （目录里没有到时落在这个峰值里的"
                         "事件）\n")
            fh.write("# n_events        = %d\n" % len(pk["events"]))
            for it in pk["events"]:
                e = it["g"]["e"]
                fh.write("#   - %s  M%s  Δ%.1f°  %s  (距极大值 %+.1f min)\n"
                         % (fmt_wall(e.t),
                            "%.1f" % e.mag if e.mag is not None else "?",
                            it["g"]["d"], e.place,
                            min(abs(tt - pk["t_max"]) for _n, tt in it["inside"])
                            / 60.0))
            fh.write("# band            = %.6g .. %.6g Hz\n" % band)
            fh.write("# asd_ref     = sqrt(median(PSD)) over all non-flagged"
                     " blocks\n")
            fh.write("# asd_avg     = sqrt(median(PSD)) over the peak's blocks\n")
            fh.write("# asd_worst   = sqrt(PSD) of the peak-maximum block\n")
            fh.write("freq_hz,asd_ref_uGal_rtHz,asd_avg_uGal_rtHz,"
                     "asd_worst_uGal_rtHz\n")
            for j in range(f.size):
                fh.write("%.6g,%.6g,%.6g,%.6g\n"
                         % (f[j], ref[j], asd_avg[j], asd_worst[j]))

        if main:
            g = main["g"]
            e = g["e"]
            title2 = ("主事件 %s  M%s  Δ%.1f°   %s"
                      % (fmt_wall(e.t),
                         "%.1f" % e.mag if e.mag is not None else "?",
                         g["d"], e.place[:38]))
        else:
            title2 = "（没有对应事件）"
        fig_info = dict(title="earthquake%d  = 异常峰值 %s .. %s\n%s"
                              % (i, fmt_wall(pk["t0"]), fmt_wall(pk["t1"]),
                                 title2))
        if a.peak_plots:
            ppath = os.path.join(asd_out, "earthquake%d.png" % i)
            draw_event(plt, ppath, f, ref, asd_avg, asd_worst, band, fig_info,
                       a.plot_bins)

        per_peak_avg.append(np.asarray(asd_avg, dtype=float))
        if pool_sum is None:
            pool_sum = np.zeros(psd_w.shape[1], dtype=float)
        pool_sum += np.asarray(psd_w, dtype=float).sum(axis=0)
        pool_n += int(psd_w.shape[0])
        rows.append(dict(no=i, pk=pk, amp=amp, ampw=ampw,
                         ratio=bp_worst / bp_med_all if bp_med_all else np.nan))
        print("  [峰值%2d] %s .. %s  %2d 块  %d 条地震  "
              "极大 %.0f x 中位 @ %s  |  ASD 平均 %.2f x / 最异常 %.2f x"
              % (i, fmt_wall(pk["t0"]), fmt_wall(pk["t1"], False), int(m.sum()),
                 len(pk["events"]), bp_worst / bp_med_all if bp_med_all else
                 float("nan"), fmt_wall(pk["t_max"], False), amp, ampw))

    if per_peak_avg:
        stack = np.vstack(per_peak_avg)
        asd_pool = np.sqrt(pool_sum / max(pool_n, 1))
        asd_each = np.sqrt(np.mean(stack ** 2, axis=0))
        asd_plain = np.mean(stack, axis=0)
        asd_med = np.median(stack, axis=0)
        allcsv = os.path.join(out_dir, "earthquake_all.csv")
        with open(allcsv, "w", encoding="utf-8") as fh:
            fh.write("# 全部异常峰值的平均 ASD，对比全段参考\n")
            fh.write("# n_peaks     = %d（%s）\n"
                     % (len(per_peak_avg),
                        " ".join("#%d" % r["no"] for r in rows)))
            fh.write("# band        = %.6g .. %.6g Hz\n" % band)
            fh.write("# asd_ref     = sqrt(median(PSD)) over all non-flagged"
                     " blocks\n")
            fh.write("# n_blocks    = %d（这些块全部合起来，每块权重 1）\n"
                     % pool_n)
            fh.write("# asd_pooled  = sqrt(sum(PSD over ALL flagged blocks)"
                     " / n_blocks)   <- 画在图上的那条\n")
            fh.write("# asd_peak_rms  = sqrt(mean over peaks of PSD_peak)"
                     "（各峰值等权，图上浅橙对照线）\n")
            fh.write("# asd_peak_mean = mean over peaks of ASD_peak"
                     "（直接对谱线取算术平均）\n")
            fh.write("# asd_peak_median = median over peaks"
                     "（峰之间强弱差几个数量级时，这条更代表典型的一个峰）\n")
            fh.write("freq_hz,asd_ref_uGal_rtHz,asd_pooled_uGal_rtHz,"
                     "asd_peak_rms_uGal_rtHz,asd_peak_mean_uGal_rtHz,"
                     "asd_peak_median_uGal_rtHz\n")
            for j in range(f.size):
                fh.write("%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n"
                         % (f[j], ref[j], asd_pool[j], asd_each[j],
                            asd_plain[j], asd_med[j]))
        allpng = os.path.join(out_dir, "earthquake_all.png")
        amp_all, amp_each = draw_overall(
            plt, allpng, f, ref, asd_pool, asd_each, band,
            dict(title="%d 个异常峰值、共 %d 块合起来的 ASD  vs  全段参考"
                       "\n%s .. %s"
                       % (len(per_peak_avg), pool_n, fmt_wall(span[0]),
                          fmt_wall(span[1])),
                 n_peaks=len(per_peak_avg), n_blocks=pool_n),
            a.plot_bins)
        print("\n  [总图] %d 个峰值、共 %d 块合成一张：%s"
              % (len(per_peak_avg), pool_n, allpng))
        print("         频带 %.3g-%.3g Hz 内平均放大 %.2f x"
              "（各峰值等权的话是 %.2f x）"
              % (band[0], band[1], amp_all, amp_each))
        print("         数据     : %s" % allcsv)

    with open(pkcsv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["peak_no", "start_bjt", "end_bjt", "dur_h",
                    "max_bjt", "ratio_max", "power_max", "n_blocks",
                    "n_events", "main_bjt", "main_mag", "main_delta_deg",
                    "main_phase", "main_arrival_bjt", "main_off_min",
                    "main_R20_off_min", "main_rule",
                    "main_place", "asd_amp_avg", "asd_amp_worst"])
        done = {r["no"]: r for r in rows}
        for i, pk in enumerate(peaks, 1):
            r = done.get(i)
            it = pk["main"]
            base = [i, fmt_wall(pk["t0"]), fmt_wall(pk["t1"]),
                    "%.2f" % pk["dur_h"], fmt_wall(pk["t_max"]),
                    "%.1f" % pk["ratio_max"], "%.6g" % pk["power_max"],
                    pk["n"], len(pk["events"])]
            if it:
                g = it["g"]
                e = g["e"]
                near, ntt = min(it["inside"],
                                key=lambda x: abs(x[1] - pk["t_max"]))
                base += [fmt_wall(e.t),
                         "" if e.mag is None else e.mag, "%.2f" % g["d"],
                         near, fmt_wall(ntt),
                         "%.1f" % ((ntt - pk["t_max"]) / 60.0),
                         "%.1f" % it["off_r20"], pk["main_rule"], e.place]
            else:
                base += ["", "", "", "", "", "", "", "", ""]
            base += ["%.3f" % r["amp"] if r else "",
                     "%.3f" % r["ampw"] if r else ""]
            w.writerow(base)


    stxt = write_summary(out_dir, rows, info)
    print("  小结     : %s" % stxt)
    if a.peak_plots and rows:
        print("  逐峰值图 : %s/earthquakeN.png  (%d 个峰值: %s)"
              % (os.path.basename(asd_out), len(rows),
                 " ".join("#%d" % r["no"] for r in rows)))
    if rows:
        print("  总图     : earthquake_all.png / .csv"
              "（%d 个峰值的平均 ASD vs 参考）" % len(rows))
    print("\n注意：这一步只读 qc_band_power.csv / qc_psd_blocks.npz，"
          "不碰 qc_exclude.txt，也不改 asd_new.py 的结果。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
