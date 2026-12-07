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


import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import earthquake_study as eq
import eqcatalog_global as cat
from seismo_tt import gc_deg, tp, ts, tsurf

try:
    import pipeline_config as pc
except Exception:
    pc = None


def cfg(name, default=None):
    return getattr(pc, name, default) if pc is not None else default


def fit_decay(t, e, t_max, e_bg0=None):
    from scipy.optimize import least_squares

    m = (t >= t_max) & np.isfinite(e) & (e > 0)
    n = int(m.sum())
    out = dict(tau_s=np.nan, e_bg=np.nan, e_amp=np.nan, r2=np.nan, n=n,
               fit=np.full(t.shape, np.nan), ok=False, reason="",
               span_s=0.0, n_tau=np.nan)
    if n < 4:
        out["reason"] = "衰减段只有 %d 块，太少了" % n
        return out
    tt, ee = t[m], e[m]
    span = float(tt[-1] - tt[0])
    out["span_s"] = span
    if span <= 0:
        out["reason"] = "衰减段跨度为 0"
        return out
    if e_bg0 is None or not np.isfinite(e_bg0):
        e_bg0 = float(np.percentile(ee, 10))
    e_bg0 = min(max(e_bg0, 1e-9), float(ee.min()))

    def model(p):
        e_bg, e_amp, tau = p
        return e_bg + e_amp * np.exp(-(tt - t_max) / tau)

    def resid(p):
        return np.log10(model(p)) - np.log10(ee)

    lo = [1e-9, 1e-9, 60.0]
    hi = [float(ee.max()) * 1.5, float(ee.max()) * 1e6, 30.0 * 86400.0]
    p0 = [e_bg0, max(float(ee.max()) - e_bg0, 1e-9), max(span / 3.0, 120.0)]
    p0 = [min(max(p0[i], lo[i]), hi[i]) for i in range(3)]
    try:
        sol = least_squares(resid, p0, bounds=(lo, hi), max_nfev=20000)
    except Exception as err:
        out["reason"] = "拟合失败：%s" % err
        return out
    e_bg, e_amp, tau = [float(v) for v in sol.x]
    r = resid(sol.x)
    ss = float(np.sum(r ** 2))
    st = float(np.sum((np.log10(ee) - np.log10(ee).mean()) ** 2))
    out.update(tau_s=tau, e_bg=e_bg, e_amp=e_amp,
               r2=(1.0 - ss / st) if st > 0 else np.nan, ok=True)
    full = e_bg + e_amp * np.exp(-(t - t_max) / tau)
    out["fit"] = np.where(t >= t_max, full, np.nan)
    out["n_tau"] = span / tau if tau > 0 else np.inf
    if out["n_tau"] < 2.5:
        out["reason"] = ("只看到 %.1f 个 τ（尾巴 %.1f min），τ 可能偏小 —— "
                         "用 --post-hours 把尾巴留长一点"
                         % (out["n_tau"], span / 60.0))
    if tau >= hi[2] * 0.99:
        out["reason"] = "τ 顶到上限，这一段基本没衰减（或者尾巴太短）"
    return out


def fit_decay_fixed(t, e, t_max, e_bg, min_ratio=1.2):
    out = dict(tau_s=np.nan, r2=np.nan, n=0, ok=False)
    if not np.isfinite(e_bg) or e_bg <= 0:
        return out
    m = (t >= t_max) & np.isfinite(e) & (e > e_bg * min_ratio)
    if int(m.sum()) < 4:
        return out
    x = t[m] - t_max
    y = np.log(e[m] - e_bg)
    s, i = np.polyfit(x, y, 1)
    if not np.isfinite(s) or s >= 0:
        return out
    yh = s * x + i
    ss = float(((y - yh) ** 2).sum())
    st = float(((y - y.mean()) ** 2).sum())
    out.update(tau_s=-1.0 / s, r2=(1.0 - ss / st) if st > 0 else np.nan,
               n=int(m.sum()), ok=True)
    return out


def load_psd(npz_path, want_bands, full_band):
    z = np.load(npz_path)
    f = z["f"].astype(float)
    psd = z["psd"].astype(float)
    t = z["t_s"].astype(float)
    df = float(f[1] - f[0]) if f.size > 1 else 1.0
    out = {}
    for lo, hi in [full_band] + list(want_bands):
        m = (f >= lo) & (f <= hi)
        if not m.any():
            continue
        out[(float(lo), float(hi))] = psd[:, m].sum(axis=1) * df
    return t, out


def associate(peaks, events, station, vsurf):
    geom = []
    for e in events:
        d = gc_deg(station[0], station[1], e.lat, e.lon)
        geom.append(dict(e=e, d=d, tP=e.t + tp(d), tS=e.t + ts(d),
                         tR=e.t + tsurf(d, vsurf)))
    out = {}
    for pk in peaks:
        ins = [g for g in geom
               if any(pk["t0"] <= tt <= pk["t1"]
                      for tt in (g["tP"], g["tS"], g["tR"]))]
        if not ins:
            continue
        ins.sort(key=lambda g: (0.0 - (g["e"].mag if g["e"].mag is not None
                                       else float("-inf")),
                                abs(g["tR"] - pk["t_max"])))
        m = ins[0]
        out[pk["no"]] = dict(mag=m["e"].mag, delta=m["d"], t=m["e"].t,
                             place=m["e"].place, n=len(ins),
                             off_r20=(m["tR"] - pk["t_max"]) / 60.0)
    return out


def _stats(x, y):
    from scipy import stats
    if len(x) < 4:
        return None
    r, p = stats.pearsonr(x, y)
    rs, ps = stats.spearmanr(x, y)
    return (float(r), float(p), float(rs), float(ps))


def _partial(x, y, z):
    from scipy import stats
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float)
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def correlate(rows, min_r2, min_ntau):
    keep = [r for r in rows
            if np.isfinite(r[1]) and np.isfinite(r[2]) and r[2] >= min_r2
            and np.isfinite(r[3]) and r[3] >= min_ntau
            and r[4] is not None and r[5] is not None]
    if len(keep) < 4:
        return None, keep
    tau = np.array([k[1] for k in keep], float)
    lt = np.log10(tau)
    M = np.array([float(k[4]) for k in keep])
    Dl = np.array([float(k[5]) for k in keep])
    res = dict(n=len(keep), m_delta=_stats(M, Dl),
               tau_m=_stats(M, tau), tau_delta=_stats(Dl, tau),
               ltau_m=_stats(M, lt), ltau_delta=_stats(Dl, lt),
               p_ltau_m_delta=_partial(M, lt, Dl),
               p_ltau_delta_m=_partial(Dl, lt, M))
    return res, keep


def fmt_corr(fh, title, c):
    if not c:
        fh.write("%s：过筛的样本不够（n < 4）\n\n" % title)
        return
    fh.write("%s   n = %d\n" % (title, c["n"]))
    if c["m_delta"]:
        fh.write("    M ~ Δ           : r=%+.3f (p=%.3f)  <- 自变量共线程度\n"
                 % (c["m_delta"][0], c["m_delta"][1]))
    for key, lab in (("tau_m", "τ   ~ M"), ("tau_delta", "τ   ~ Δ"),
                     ("ltau_m", "logτ ~ M"), ("ltau_delta", "logτ ~ Δ")):
        v = c.get(key)
        if v:
            fh.write("    %-15s : Pearson r=%+.3f (p=%.3f)  "
                     "Spearman r=%+.3f (p=%.3f)\n"
                     % (lab, v[0], v[1], v[2], v[3]))
    fh.write("    偏相关 logτ~M |Δ : r=%+.3f (p=%.3f)\n" % c["p_ltau_m_delta"])
    fh.write("    偏相关 logτ~Δ |M : r=%+.3f (p=%.3f)\n" % c["p_ltau_delta_m"])
    if c["n"] < 12:
        fh.write("    注意：n 只有 %d，去掉一个点就可能翻盘。\n" % c["n"])
    fh.write("\n")


def draw(plt, path, t, e, fit, t_max, t0, t1, info):
    dt = [eq.ep_to_wall(x) for x in t]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.semilogy(dt, e, "o-", ms=3.2, lw=0.9, color="#1f6fb4",
                label="频带能量（0.03-0.08 Hz）")
    ax.semilogy(dt, np.where(np.isfinite(fit), fit, np.nan), "-",
                lw=2.0, color="#d62728", label="e 指数拟合")
    ax.axvline(eq.ep_to_wall(t_max), color="#444444", ls=":", lw=1.1)
    ax.axvspan(eq.ep_to_wall(t0), eq.ep_to_wall(t1),
               color="#ff7f0e", alpha=0.13, lw=0)
    if np.isfinite(info.get("e_bg", np.nan)):
        ax.axhline(info["e_bg"], color="#2ca02c", ls="--", lw=1.1,
                   label="拟合底噪 %.3g" % info["e_bg"])
    ax.set_xlabel("北京时间")
    ax.set_ylabel("频带能量 / µGal²")
    ax.set_title(info["title"], fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    if info.get("note"):
        ax.text(0.01, 0.02, info["note"], transform=ax.transAxes,
                fontsize=8.5, color="#666666", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


BAND_COLORS = ["#1f6fb4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]


def draw_bands(plt, path, t, curves, t_max, t0, t1, info):
    dt = [eq.ep_to_wall(x) for x in t]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for k, (lab, e, fit) in enumerate(curves):
        c = BAND_COLORS[k % len(BAND_COLORS)]
        ax.semilogy(dt, e, "o-", ms=2.4, lw=0.8, color=c, alpha=0.75,
                    label=lab)
        if fit is not None and np.any(np.isfinite(fit)):
            ax.semilogy(dt, np.where(np.isfinite(fit), fit, np.nan), "-",
                        lw=2.0, color=c, alpha=0.95)
    ax.axvline(eq.ep_to_wall(t_max), color="#444444", ls=":", lw=1.1)
    ax.axvspan(eq.ep_to_wall(t0), eq.ep_to_wall(t1),
               color="#ff7f0e", alpha=0.10, lw=0)
    ax.set_xlabel("北京时间")
    ax.set_ylabel("频带能量 / µGal²")
    ax.set_title(info["title"], fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    if info.get("note"):
        ax.text(0.01, 0.02, info["note"], transform=ax.transAxes,
                fontsize=8.5, color="#555555", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def parse_bands(text):
    out = []
    for part in str(text).split():
        lo, hi = part.replace("-", ":").split(":")
        out.append((float(lo), float(hi)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="地震异常段的能量衰减：e 指数拟合求 τ（含分频带）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--qc", default=None,
                    help="qc_band_power.csv（默认 <ASD_DIR>/qc_band_power.csv）")
    ap.add_argument("--psd", default=None,
                    help="逐块 PSD 缓存（默认 <ASD_DIR>/qc_psd_blocks.npz）")
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 <EQ_TIME_DIR>）")
    ap.add_argument("--catalog", default=None,
                    help="目录 CSV（默认 <EQ_DIR>/catalog.csv）")
    ap.add_argument("--peak-table", default=None,
                    help="earthquake_peaks.csv；没有目录 CSV 时退而用它")
    ap.add_argument("--station", default=None, help="台站 纬度,经度")
    ap.add_argument("--vsurf", type=float, default=None,
                    help="20 s 面波群速度 km/s")
    ap.add_argument("--bands", default="0.030-0.040 0.040-0.060 0.060-0.080",
                    help="要另外拟合的子带，空格分隔")
    ap.add_argument("--band-tmax", choices=("own", "global"), default="own",
                    help="子带的衰减起点用该子带自己的极大值(own，默认)"
                         "还是整带的极大值(global)；频散会让两者错位")
    ap.add_argument("--threshold", type=float, default=None,
                    help="覆盖文件里的 flag：ratio > 这个值算异常")
    ap.add_argument("--min-duration-h", type=float, default=None,
                    help="峰值合并后短于这个小时数的不处理（0 = 全都算）")
    ap.add_argument("--pre-hours", type=float, default=None,
                    help="峰值起点往前多截多少小时")
    ap.add_argument("--post-hours", type=float, default=None,
                    help="峰值终点往后多截多少小时（衰减尾巴）")
    ap.add_argument("--max-peaks", type=int, default=None,
                    help="最多画几个峰值")
    ap.add_argument("--min-r2", type=float, default=0.5,
                    help="算相关性时，R2 低于这个的 tau 丢掉")
    ap.add_argument("--min-ntau", type=float, default=3.0,
                    help="算相关性时，观察到的 tau 数低于这个的丢掉")
    args = ap.parse_args(argv)

    root = os.environ.get("TIDE_ROOT") or (
        os.path.dirname(HERE) if pc is None else pc.ROOT)
    asd_dir = cfg("ASD_DIR", os.path.join(root, "pipeline_out", "ASD"))
    eq_dir = cfg("EQ_DIR", os.path.join(asd_dir, "earthquake"))
    out_dir = args.out or cfg("EQ_TIME_DIR",
                              os.path.join(eq_dir, "earthquake_time"))
    qc_path = args.qc or os.path.join(asd_dir, "qc_band_power.csv")
    psd_path = args.psd or os.path.join(asd_dir, "qc_psd_blocks.npz")
    cat_path = args.catalog or os.path.join(eq_dir, "catalog.csv")
    pre = (args.pre_hours if args.pre_hours is not None
           else cfg("EQ_DECAY_PRE_SEC", 1800.0) / 3600.0)
    post = (args.post_hours if args.post_hours is not None
            else cfg("EQ_DECAY_POST_SEC", 14400.0) / 3600.0)
    min_dur = (args.min_duration_h if args.min_duration_h is not None
               else cfg("QC_MIN_DURATION_H", 0.5))
    block_sec = cfg("QC_BLOCK_SEC", 400.0)
    full_band = tuple(cfg("QC_BAND", (0.03, 0.08)))
    sub_bands = parse_bands(args.bands)
    station = args.station or cfg("EQ_STATION", (32.06, 118.80))
    if isinstance(station, str):
        station = tuple(float(x) for x in station.replace("，", ",").split(","))
    vsurf = args.vsurf if args.vsurf is not None else cfg("EQ_VSURF_KM_S", 3.20)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 76)
    print("地震异常段的能量衰减（e 指数拟合）")
    print("=" * 76)
    print("  输入     : %s" % qc_path)
    print("  输出目录 : %s" % out_dir)

    bp = eq.read_band_power(qc_path)
    peaks, dropped = eq.peaks_from_band_power(bp, args.threshold, min_dur,
                                              block_sec)
    print("  异常峰值 : %d 个 >= %.2f h（另有 %d 个更短，不处理）"
          % (len(peaks), min_dur, len(dropped)))
    if not peaks:
        print("\n没有峰值，什么都不做。想看短的就把 --min-duration-h 调小。")
        return 0

    mains = {}
    if os.path.exists(cat_path):
        try:
            events = cat.load_csv(cat_path)
            mains = associate(peaks, events, station, vsurf)
            print("  目录     : %s（%d 条事件，关联上 %d 个峰值）"
                  % (os.path.basename(cat_path), len(events), len(mains)))
        except Exception as err:
            print("  [警告] 目录读不了（%s），改用峰值表" % err)
    if not mains:
        pt = args.peak_table or os.path.join(eq_dir, "earthquake_peaks.csv")
        if os.path.exists(pt):
            with open(pt, "r", encoding="utf-8-sig", newline="") as fh:
                for r in csv.DictReader(fh):
                    try:
                        no = int(r["peak_no"])
                    except (KeyError, ValueError):
                        continue
                    try:
                        mag = float(r["main_mag"]) if r.get("main_mag") else None
                        dlt = (float(r["main_delta_deg"])
                               if r.get("main_delta_deg") else None)
                    except ValueError:
                        mag = dlt = None
                    mains[no] = dict(mag=mag, delta=dlt, t=None,
                                     place=r.get("main_place", ""), n=None,
                                     off_r20=None, bjt=r.get("main_bjt", ""))
            print("  峰值表   : %s（%d 行）" % (pt, len(mains)))

    t_psd, band_power = None, {}
    if os.path.exists(psd_path):
        try:
            t_psd, band_power = load_psd(psd_path, sub_bands, full_band)
            chk = band_power.get(full_band)
            if chk is None:
                pass
            elif chk.size != bp["power"].size:
                print("  [警告] PSD 块数 %d 与 qc_band_power 行数 %d 不一致，"
                      "跳过不分频带" % (chk.size, bp["power"].size))
                band_power = {}
            else:
                rel = np.median(np.abs(chk - bp["power"])
                                / np.maximum(bp["power"], 1e-12))
                print("  子带能量 : %s（整带与小表对拍，中位相对差 %.2e）"
                      % (os.path.basename(psd_path), rel))
        except Exception as err:
            print("  [警告] 读 %s 失败（%s），不做分频带" % (psd_path, err))
            band_power = {}
    else:
        print("  [提示] 没有 %s，不做分频带（跑一次菜单 [5] 就会生成）"
              % os.path.basename(psd_path))
    if band_power:
        print("  子带     : %s"
              % "  ".join("%.3f-%.3f" % b for b in sub_bands))

    t_all = bp["t"]
    e_all = bp["power"]
    med_all = float(np.median(e_all))
    floor0 = float(np.percentile(e_all, 20))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eq.setup_cjk(plt)

    rows, band_rows = [], []
    figlist = peaks if args.max_peaks is None else peaks[:args.max_peaks]
    print("\n逐个峰值拟合：")
    for idx, pk in enumerate(figlist):
        lo = pk["t0"] - pre * 3600.0
        hi = pk["t1"] + post * 3600.0
        if idx > 0:
            lo = max(lo, figlist[idx - 1]["t1"])
        if idx + 1 < len(figlist) and figlist[idx + 1]["t0"] < hi:
            hi = figlist[idx + 1]["t0"]
            print("  [%2d]  [后窗被下一个峰值截到 %s]"
                  % (pk["no"], eq.fmt_wall(hi, False)))
        m = (t_all >= lo) & (t_all <= hi)
        if not m.any():
            print("  [%2d] 窗口内没有块，跳过" % pk["no"])
            continue
        t, e = t_all[m], e_all[m]
        fl = bp["flag"][m]

        quiet = e[(t < pk["t0"]) | (t > pk["t1"])]
        e_bg0 = float(np.percentile(quiet, 20)) if quiet.size >= 3 else floor0
        res = fit_decay(t, e, pk["t_max"], e_bg0)

        mr = mains.get(pk["no"]) or {}
        if res["ok"]:
            head = ("earthquake%d   整带 %.3f-%.3f Hz  衰减时间 τ = %.2f min"
                    " (%.4g s)   R²=%.3f"
                    % (pk["no"], full_band[0], full_band[1],
                       res["tau_s"] / 60.0, res["tau_s"], res["r2"]))
        else:
            head = "earthquake%d   拟合没成功：%s" % (pk["no"], res["reason"])
        line2 = ("峰值 %s .. %s （极大值 %s）"
                 % (eq.fmt_wall(pk["t0"]), eq.fmt_wall(pk["t1"]),
                    eq.fmt_wall(pk["t_max"], False)))
        if mr:
            if mr.get("t") is not None:
                line2 += "  ｜ 主事件 %s M%s Δ%.1f°  %s" % (
                    eq.fmt_wall(mr["t"]),
                    "%.1f" % mr["mag"] if mr["mag"] is not None else "?",
                    mr["delta"], mr["place"][:24])
            elif mr.get("bjt"):
                line2 += "  ｜ 主事件 %s M%s" % (mr["bjt"], mr.get("mag", "?"))
        info = dict(e_bg=res["e_bg"], note="", title=head + "\n" + line2)
        if res["ok"] and res["reason"]:
            info["note"] = res["reason"]

        cpath = os.path.join(out_dir, "earthquake%d.csv" % pk["no"])
        with open(cpath, "w", encoding="utf-8") as fh:
            fh.write("# earthquake%d —— 频带能量随时间 + e 指数拟合\n" % pk["no"])
            fh.write("# band        = %.6g .. %.6g Hz, block = %.0f s\n"
                     % (full_band[0], full_band[1], block_sec))
            fh.write("# peak_window = %s .. %s   (%d 块)\n"
                     % (eq.fmt_wall(pk["t0"]), eq.fmt_wall(pk["t1"]), pk["n"]))
            fh.write("# peak_max    = %s   能量 %.6g uGal^2 (中位 %.6g)\n"
                     % (eq.fmt_wall(pk["t_max"]), pk["power_max"], med_all))
            fh.write("# model       = E(t) = E_bg + E_amp*exp(-(t-t_max)/tau),"
                     "  t >= t_max, 拟合在 log10 空间\n")
            if res["ok"]:
                fh.write("# tau         = %.6g s = %.4g min = %.4g h\n"
                         % (res["tau_s"], res["tau_s"] / 60.0,
                            res["tau_s"] / 3600.0))
                fh.write("# E_bg, E_amp = %.6g , %.6g uGal^2\n"
                         % (res["e_bg"], res["e_amp"]))
                fh.write("# R2(log10)   = %.4f    拟合用了 %d 块，尾巴 %.1f min"
                         " = %.1f 个 tau\n"
                         % (res["r2"], res["n"], res["span_s"] / 60.0,
                            res["n_tau"]))
            else:
                fh.write("# 拟合失败：%s\n" % res["reason"])
            if mr:
                fh.write("# main_event  = M%s  Δ%s°  %s\n"
                         % ("%.1f" % mr["mag"] if mr.get("mag") is not None
                            else "?", mr.get("delta", "?"),
                            mr.get("place", "")))
            fh.write("# in_peak = 该块属于峰值窗；in_fit = 参与了拟合\n")
            fh.write("bjt,t_s,band_power_uGal2,ratio,flag,in_peak,in_fit,"
                     "fit_uGal2\n")
            for k in range(t.size):
                fh.write("%s,%.3f,%.8g,%.6g,%d,%d,%d,%s\n"
                         % (eq.fmt_wall(t[k]), t[k], e[k],
                            e[k] / med_all if med_all else np.nan,
                            int(fl[k]),
                            1 if (pk["t0"] <= t[k] <= pk["t1"]) else 0,
                            1 if (t[k] >= pk["t_max"] and res["ok"]) else 0,
                            ("%.8g" % res["fit"][k])
                            if np.isfinite(res["fit"][k]) else ""))

        draw(plt, os.path.join(out_dir, "earthquake%d.png" % pk["no"]),
             t, e, res["fit"], pk["t_max"], pk["t0"], pk["t1"], info)

        rows.append(dict(no=pk["no"], pk=pk, res=res, n_block=int(t.size),
                         M=mr.get("mag"), D=mr.get("delta")))
        band_rows.append(dict(no=pk["no"], band=full_band, res=res,
                              label="%.3f-%.3f" % full_band,
                              M=mr.get("mag"), D=mr.get("delta")))

        bandtxt = []
        if band_power:
            curves = [("整带 %.3f-%.3f Hz" % full_band, e, res["fit"])]
            for b in sub_bands:
                eb = band_power.get(b)
                if eb is None or eb.size != bp["power"].size:
                    continue
                em = eb[m]
                qb = em[(t < pk["t0"]) | (t > pk["t1"])]
                bg0 = (float(np.percentile(qb, 20)) if qb.size >= 3
                       else float(np.percentile(eb, 20)))
                tb = pk["t_max"]
                if args.band_tmax == "own":
                    inside = (t >= pk["t0"]) & (t <= pk["t1"])
                    if inside.any():
                        tb = float(t[inside][int(np.argmax(em[inside]))])
                rb = fit_decay(t, em, tb, bg0)
                rb["t_start"] = tb
                rf = fit_decay_fixed(t, em, tb, bg0)
                rb["tau_fixed_s"] = rf["tau_s"]
                rb["r2_fixed"] = rf["r2"]
                lab = "%.3f-%.3f Hz" % b
                curves.append((lab, em, rb["fit"]))
                band_rows.append(dict(no=pk["no"], band=b, res=rb,
                                      label=lab, M=mr.get("mag"),
                                      D=mr.get("delta")))
                bandtxt.append("%s τ=%s" % (
                    lab,
                    "%.2f min (R²=%.2f, %.1fτ)"
                    % (rb["tau_s"] / 60.0, rb["r2"], rb["n_tau"])
                    if rb["ok"] else "失败"))
            binfo = dict(note="   ".join(bandtxt),
                         title="earthquake%d  分频带衰减\n%s"
                               % (pk["no"], line2))
            draw_bands(plt, os.path.join(out_dir, "earthquake%d_bands.png"
                                         % pk["no"]),
                       t, curves, pk["t_max"], pk["t0"], pk["t1"], binfo)

        if res["ok"]:
            warn = ("   <- %s" % res["reason"]) if res["reason"] else ""
            print("  [%2d] %s  尾巴%5.1fmin=%4.1fτ  τ=%7.1f s (%6.2f min)"
                  "  R²=%.3f  底噪 %6.3g%s"
                  % (pk["no"], eq.fmt_wall(pk["t_max"], False),
                     res["span_s"] / 60.0, res["n_tau"], res["tau_s"],
                     res["tau_s"] / 60.0, res["r2"], res["e_bg"], warn))
            for txt in bandtxt:
                print("        " + txt)
        else:
            print("  [%2d] %s  拟合没成功：%s"
                  % (pk["no"], eq.fmt_wall(pk["t0"], False), res["reason"]))

    dcsv = os.path.join(out_dir, "earthquake_decay.csv")
    with open(dcsv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["peak_no", "peak_start_bjt", "peak_end_bjt",
                    "peak_max_bjt", "peak_power_uGal2", "n_blocks",
                    "tau_s", "tau_min", "tau_h", "E_bg_uGal2", "E_amp_uGal2",
                    "r2_log10", "n_fit_blocks", "tail_min", "n_tau_observed",
                    "main_bjt", "main_mag", "main_delta_deg",
                    "main_R20_off_min", "main_n_events", "main_place",
                    "note"])
        for r in rows:
            pk, res = r["pk"], r["res"]
            mr = mains.get(pk["no"]) or {}
            w.writerow([pk["no"], eq.fmt_wall(pk["t0"]), eq.fmt_wall(pk["t1"]),
                        eq.fmt_wall(pk["t_max"]), "%.6g" % pk["power_max"],
                        r["n_block"],
                        "" if not res["ok"] else "%.6g" % res["tau_s"],
                        "" if not res["ok"] else "%.4f" % (res["tau_s"] / 60.0),
                        "" if not res["ok"] else "%.4f" % (res["tau_s"] / 3600.0),
                        "" if not np.isfinite(res.get("tau_fixed_s", np.nan))
                        else "%.4f" % (res["tau_fixed_s"] / 60.0),
                        "" if (not res["ok"] or not np.isfinite(
                            res.get("tau_fixed_s", np.nan)))
                        else "%.3g" % (res["tau_fixed_s"] / res["tau_s"]),
                        "" if not np.isfinite(res.get("r2_fixed", np.nan))
                        else "%.4f" % res["r2_fixed"],
                        "" if not res["ok"] else "%.6g" % res["e_bg"],
                        "" if not res["ok"] else "%.6g" % res["e_amp"],
                        "" if not res["ok"] else "%.4f" % res["r2"],
                        res["n"],
                        "%.1f" % (res["span_s"] / 60.0) if res["ok"] else "",
                        "%.2f" % res["n_tau"] if res["ok"] else "",
                        eq.fmt_wall(mr["t"]) if mr.get("t") is not None
                        else mr.get("bjt", ""),
                        "" if mr.get("mag") is None else mr.get("mag"),
                        "" if mr.get("delta") is None else "%.2f" % mr["delta"],
                        "" if mr.get("off_r20") is None
                        else "%.1f" % mr["off_r20"],
                        mr.get("n", ""), mr.get("place", ""),
                        res["reason"]])

    bdcsv = os.path.join(out_dir, "earthquake_decay_bands.csv")
    btxt = os.path.join(out_dir, "earthquake_decay_bands.txt")
    with open(bdcsv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["peak_no", "band_lo_hz", "band_hi_hz",
                    "band_period_s", "fit_start_bjt",
                    "tau_s", "tau_min", "tau_h",
                    "tau_floor_fixed_min", "ratio_fixed_over_float",
                    "r2_floor_fixed",
                    "E_bg_uGal2", "E_amp_uGal2", "r2_log10", "n_fit_blocks",
                    "tail_min", "n_tau_observed",
                    "main_mag", "main_delta_deg", "note"])
        for r in band_rows:
            res = r["res"]
            lo, hi = r["band"]
            w.writerow([r["no"], "%.4f" % lo, "%.4f" % hi,
                        "%.1f-%.1f" % (1.0 / hi, 1.0 / lo),
                        eq.fmt_wall(res.get("t_start", np.nan))
                        if res.get("t_start") else "",
                        "" if not res["ok"] else "%.6g" % res["tau_s"],
                        "" if not res["ok"] else "%.4f" % (res["tau_s"] / 60.0),
                        "" if not res["ok"] else "%.4f" % (res["tau_s"] / 3600.0),
                        "" if not np.isfinite(res.get("tau_fixed_s", np.nan))
                        else "%.4f" % (res["tau_fixed_s"] / 60.0),
                        "" if (not res["ok"] or not np.isfinite(
                            res.get("tau_fixed_s", np.nan)))
                        else "%.3g" % (res["tau_fixed_s"] / res["tau_s"]),
                        "" if not np.isfinite(res.get("r2_fixed", np.nan))
                        else "%.4f" % res["r2_fixed"],
                        "" if not res["ok"] else "%.6g" % res["e_bg"],
                        "" if not res["ok"] else "%.6g" % res["e_amp"],
                        "" if not res["ok"] else "%.4f" % res["r2"],
                        res["n"],
                        "%.1f" % (res["span_s"] / 60.0) if res["ok"] else "",
                        "%.2f" % res["n_tau"] if res["ok"] else "",
                        "" if r["M"] is None else r["M"],
                        "" if r["D"] is None else "%.2f" % r["D"],
                        res["reason"]])

    corrs = {}
    groups = {}
    for r in band_rows:
        groups.setdefault(r["band"], []).append(r)
    allbands = [full_band] + [b for b in sub_bands]
    with open(btxt, "w", encoding="utf-8") as fh:
        fh.write("τ 和 震中距 Δ / 震级 M 的关系（分频带）\n")
        fh.write("=" * 60 + "\n")
        fh.write("输入      = %s\n" % qc_path)
        fh.write("筛选      = R² >= %.2f 且 观察到 >= %.1f 个 τ\n"
                 % (args.min_r2, args.min_ntau))
        fh.write("主事件    = 关联地震里震级最大的那条（并列取 R20 最近）\n")
        fh.write("说明      = 0.03-0.08 Hz 拆成子带后各拟合一个 τ。"
                 "低频 τ 更大 = 频散 + 吸收的正常表现。\n\n")
        fh.write("各频带的 τ 中位数（只统计过筛的）：\n")
        for b in allbands:
            g = groups.get(b) or []
            oks = [x["res"]["tau_s"] for x in g
                   if x["res"]["ok"] and x["res"]["r2"] >= args.min_r2
                   and x["res"]["n_tau"] >= args.min_ntau]
            fh.write("  %.3f-%.3f Hz (%4.1f-%4.1f s)  n=%-3d  τ 中位 %s\n"
                     % (b[0], b[1], 1.0 / b[1], 1.0 / b[0], len(oks),
                        "%.2f min" % (np.median(oks) / 60.0) if oks else "—"))
        fh.write("\n【底噪当自由参数 vs 底噪钉死】—— τ 可不可信就看这两列\n")
        fh.write("  子带              浮动底噪 τ中位    固定底噪 τ中位   中位倍数\n")
        for b in allbands:
            g = groups.get(b) or []
            tf = np.array([x["res"]["tau_s"] / 60.0 for x in g
                           if x["res"]["ok"]])
            tk = np.array([x["res"]["tau_fixed_s"] / 60.0 for x in g
                           if np.isfinite(x["res"].get("tau_fixed_s", np.nan))])
            if tf.size and tk.size:
                fh.write("  %.3f-%.3f Hz    %8.2f min      %8.2f min      %8.1fx\n"
                         % (b[0], b[1], np.median(tf), np.median(tk),
                            np.median(tk) / np.median(tf)))
        fh.write("  倍数 ~1 说明底噪拿得准；差几倍甚至几十倍 = 这个 τ 不"
                 "可信，换底噪的取法结论就翻。\n")
        fh.write("\n")
        for b in allbands:
            rr = [(x["label"], x["res"]["tau_s"], x["res"]["r2"],
                   x["res"]["n_tau"], x["M"], x["D"])
                  for x in (groups.get(b) or [])]
            c, _keep = correlate(rr, args.min_r2, args.min_ntau)
            corrs[b] = c
            fmt_corr(fh, "【%.3f-%.3f Hz】" % b, c)
        c, _keep = correlate([(x["label"], x["res"]["tau_s"], x["res"]["r2"],
                               x["res"]["n_tau"], x["M"], x["D"])
                              for x in band_rows], args.min_r2, args.min_ntau)
        corrs["__all__"] = c
        fmt_corr(fh, "【所有频带混在一起】", c)

    for b in allbands:
        c = corrs.get(b)
        if not c:
            continue
        md, ld = c["m_delta"], c["ltau_delta"]
        print("  [%.3f-%.3f Hz] n=%d  M~Δ r=%+.2f  |  logτ~Δ r=%+.3f(p=%.3f)"
              "  偏相关(扣M) r=%+.3f(p=%.3f)"
              % (b[0], b[1], c["n"], md[0] if md else float("nan"),
                 ld[0], ld[1], c["p_ltau_delta_m"][0], c["p_ltau_delta_m"][1]))

    dtxt = os.path.join(out_dir, "earthquake_decay.txt")
    with open(dtxt, "w", encoding="utf-8") as fh:
        fh.write("地震异常段的能量衰减（e 指数拟合，整带）\n")
        fh.write("=" * 60 + "\n")
        fh.write("输入        = %s\n" % qc_path)
        fh.write("判据频带    = %.4g - %.4g Hz   块长 %.0f s\n"
                 % (full_band[0], full_band[1], block_sec))
        fh.write("拟合模型    = E(t) = E_bg + E_amp*exp(-(t-t_max)/tau),"
                 " t >= t_max（log10 空间最小二乘）\n")
        fh.write("截取范围    = 峰值前 %.2f h .. 峰值后 %.2f h\n" % (pre, post))
        fh.write("主事件      = 关联地震里震级最大的那条"
                 "（震级并列取 R20 离峰值极大值最近）\n")
        fh.write("异常峰值    = %d 个 >= %.2f h\n\n" % (len(peaks), min_dur))
        fh.write("  [峰值]  峰值极大值时刻   块数   尾巴(min)  观察τ数"
                 "     τ (min)     R²      底噪 µGal²   M     Δ°     主事件\n")
        for r in rows:
            pk, res = r["pk"], r["res"]
            mr = mains.get(pk["no"]) or {}
            who = mr.get("place", "")[:26]
            mag = "%.1f" % mr["mag"] if mr.get("mag") is not None else "—"
            dlt = "%.1f" % mr["delta"] if mr.get("delta") is not None else "—"
            if res["ok"]:
                fh.write("  [%2d]  %s   %3d  %8.1f  %8.1f  %10.2f  %6.3f"
                         "  %10.4g  %4s  %5s  %s%s\n"
                         % (pk["no"], eq.fmt_wall(pk["t_max"]), r["n_block"],
                            res["span_s"] / 60.0, res["n_tau"],
                            res["tau_s"] / 60.0, res["r2"], res["e_bg"],
                            mag, dlt, who,
                            ("   [%s]" % res["reason"]) if res["reason"] else ""))
            else:
                fh.write("  [%2d]  %s   %3d   %s\n"
                         % (pk["no"], eq.fmt_wall(pk["t_max"]), r["n_block"],
                            res["reason"]))
        fh.write("\n分频带的 τ 和相关性见 earthquake_decay_bands.txt\n")

    print("\n  汇总表   : %s" % dcsv)
    print("  分频带表 : %s" % bdcsv)
    print("  分频带文 : %s" % btxt)
    print("  汇总文字 : %s" % dtxt)
    print("  逐峰值的图和表在 %s/earthquakeN.png / .csv / _bands.png" % out_dir)
    print("\n注意：只读 qc_band_power.csv / qc_psd_blocks.npz / catalog.csv，"
          "不碰 qc_exclude.txt、回归和 ASD。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
