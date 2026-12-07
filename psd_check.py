#!/usr/bin/env python3

from __future__ import annotations

import argparse
import glob
import os
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass


import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import laser_to_displacement as l2d

try:
    from scipy.signal import welch
except ImportError:
    sys.exit("需要 scipy：pip install scipy")


def spectrum(x, fs, nperseg, kind="asd", detrend="linear"):
    nperseg = max(8, min(int(nperseg), x.size))
    noverlap = 0 if nperseg >= x.size else nperseg // 2
    f, pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                   detrend=detrend, window="hann", scaling="density")
    pxx = np.maximum(pxx, 0.0)
    return f, (np.sqrt(pxx) if kind == "asd" else pxx)


def peaks_in(f, y, lo, hi, topn=6):
    m = (f >= lo) & (f <= hi) & np.isfinite(y)
    if m.sum() < 3:
        return []
    ff, yy = f[m], y[m]
    idx = [i for i in range(1, len(yy) - 1)
           if yy[i] > yy[i - 1] and yy[i] >= yy[i + 1]]
    idx.sort(key=lambda i: -yy[i])
    return [(float(ff[i]), float(yy[i])) for i in idx[:topn]]


def main(argv=None):
    ap = argparse.ArgumentParser(description="逐级 PSD 对比")
    ap.add_argument("--laser", default=None, help="laser 目录")
    ap.add_argument("--coeff", default=None, help="calib_coefficients_*.json")
    ap.add_argument("--curve", default=None, help="calib_curve_*.csv")
    ap.add_argument("--out", default=None, help="输出目录")
    ap.add_argument("--hours", type=float, default=0.0, help="只取前 N 小时")
    ap.add_argument("--nperseg", type=int, default=0,
                    help="统一段长（采样点）；0 = 各级自动")
    ap.add_argument("--rate", type=float, default=20.0, help="降采样目标，默认 20")
    ap.add_argument("--kind", choices=["asd", "psd"], default="asd")
    ap.add_argument("--year", type=int, default=None)
    a = ap.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ldir = a.laser or os.path.join(root, "laser")
    outc = a.out or os.path.join(root, "pipeline_out")
    os.makedirs(outc, exist_ok=True)

    year = a.year
    if year is None:
        try:
            import pipeline_config as pc
            year = pc.YEAR
        except Exception:
            year = 2026

    def pick(name, *cands):
        if name:
            return name
        for c in cands:
            if c and os.path.exists(c):
                return c
        return None

    coeff = pick(a.coeff,
                 os.path.join(outc, "calib_coefficients_100s.json"),
                 os.path.join(outc, "calib_coefficients_10s.json"),
                 os.path.join(root, "calib_coefficients_100s.json"))
    curve = pick(a.curve,
                 os.path.join(outc, "calib_curve_100s.csv"),
                 os.path.join(outc, "calib_curve_10s.csv"))
    if coeff is None or curve is None:
        sys.exit("[错误] 找不到标定文件（calib_coefficients_*.json / "
                 "calib_curve_*.csv），用 --coeff/--curve 指定")

    a_poly, meta = l2d.load_poly(coeff)
    x_lo, x_hi = l2d.load_x_range(curve)
    lut = l2d.build_lut(a_poly, x_lo, x_hi)
    w0_2 = float(meta.get("w0_2", 127.9101))
    f0 = float(meta.get("f0", 1.8))
    print("标定   : %s" % os.path.basename(coeff))
    print("         f0 = %.4f Hz   w0^2 = %.6f s^-2" % (f0, w0_2))

    files = []
    for p in sorted(glob.glob(os.path.join(ldir, "*.txt"))):
        ts = l2d.parse_start_time(p, year)
        if ts is not None:
            files.append((ts, p))
    files.sort()
    if not files:
        sys.exit("[错误] %s 里没有可识别的 laser 文件" % ldir)

    if a.hours > 0:
        t_end = files[0][0] + a.hours * 3600.0
        files = [f for f in files if f[0] <= t_end]
    print("laser  : %d 个文件（%.2f h）"
          % (len(files), len(files) * 100.0 / 3600.0))

    ts, ref, sig = [], [], []
    for t0, p in files:
        m = np.loadtxt(p, comments="#", ndmin=2)
        if m.size == 0:
            continue
        ts.append(t0 + m[:, 0])
        ref.append(m[:, 1])
        sig.append(m[:, 2])
    t = np.concatenate(ts)
    ref = np.concatenate(ref)
    sig = np.concatenate(sig)
    o = np.argsort(t)
    t, ref, sig = t[o], ref[o], sig[o]
    dur = float(t[-1] - t[0])
    n = t.size
    fs100 = (n - 1) / dur if dur > 0 else 100.0
    print("         %d 点，%.3f h，fs = %.4f Hz"
          % (n, dur / 3600.0, fs100))

    ratio = sig / ref
    x = l2d.invert_ratio(a_poly, ratio, lut)
    a100 = (x - np.median(x)) * w0_2
    step = max(1, int(round(fs100 / a.rate)))
    nfit = (a100.size // step) * step
    a20 = a100[:nfit].reshape(-1, step).mean(axis=1)
    fs20 = fs100 / step
    print("降采样 : %d 点平均 -> %.4f Hz（%d 点）"
          % (step, fs20, a20.size))

    stages = [("ratio=I_sig/I_ref", ratio, fs100),
              ("x = f^-1(ratio)  [nm]", x - np.median(x), fs100),
              ("a = x*w0^2 @%.0fHz" % fs100, a100, fs100),
              ("a decimated @%.0fHz" % fs20, a20, fs20)]

    res = []
    for nm, xx, fs in stages:
        nper = a.nperseg if a.nperseg > 0 else int(fs * 400)
        f, y = spectrum(xx, fs, nper, a.kind)
        res.append((nm, f, y, nper, fs))
        print("  %-26s nperseg=%-7d df=%.4g Hz  n=%d"
              % (nm, nper, f[1] - f[0], f.size))

    print("\nLocal peaks in 0.02 - 0.3 Hz (top 5):")
    for nm, f, y, _nper, _fs in res:
        pk = peaks_in(f, y, 0.02, 0.3, 5)
        if not pk:
            print("  %-26s (no local peak)" % nm)
            continue
        txt = "  ".join("%.4fHz:%.3g" % (p, v) for p, v in pk)
        print("  %-26s %s" % (nm, txt))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#888888", "#1f6fb4", "#d95f02", "#2ca02c"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 10))

    for (nm, f, y, _n, _fs), c in zip(res, colors):
        ax[0].loglog(f[1:], y[1:], "-", lw=1.1, color=c, label=nm)
    ax[0].axvspan(0.02, 0.3, color="#c7d9ea", alpha=0.4, lw=0)
    ax[0].axvspan(0.04, 0.08, color="#f2c7c7", alpha=0.5, lw=0)
    ax[0].set_xlabel("Frequency / Hz")
    ax[0].set_ylabel("ASD" if a.kind == "asd" else "PSD")
    ax[0].set_title("Stage-by-stage ASD:  gray=ratio  blue=x[nm]  "
                    "orange=a@100Hz  green=a@20Hz")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend(fontsize=9, loc="lower left")

    for (nm, f, y, _n, _fs), c in zip(res, colors):
        m = (f >= 0.005) & (f <= 0.5) & (y > 0)
        if m.sum() < 5:
            continue
        yy = y[m] / np.median(y[m])
        ax[1].semilogy(f[m], yy, "-", lw=1.1, color=c, label=nm)
    ax[1].axvspan(0.04, 0.08, color="#f2c7c7", alpha=0.5, lw=0,
                  label="0.04-0.08 Hz (disputed)")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Frequency / Hz")
    ax[1].set_ylabel("normalised to own median")
    ax[1].set_title("Normalised shapes: curves overlap => every stage "
                    "gives the same spectrum")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(fontsize=9)

    fig.tight_layout()
    png = os.path.join(outc, "psd_stage_compare.png")
    fig.savefig(png, dpi=130)
    plt.close(fig)

    csv = os.path.join(outc, "psd_stage_compare.csv")
    with open(csv, "w", encoding="utf-8") as fh:
        fh.write("# stage,f_hz,value\n")
        for nm, f, y, _n, _s in res:
            for k in range(1, min(f.size, y.size)):
                fh.write("%s,%.8g,%.8g\n"
                         % (nm.replace(",", ";"), f[k], y[k]))

    print("\n[√] %s" % png)
    print("[√] %s" % csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
