#!/usr/bin/env python3

from __future__ import annotations

try:
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import pipeline_config as _pc
    QC_BAND = tuple(getattr(_pc, "QC_BAND", (0.03, 0.08)))
    QC_THRESHOLD = float(getattr(_pc, "QC_THRESHOLD", 3.0))
    QC_MIN_DURATION_H = float(getattr(_pc, "QC_MIN_DURATION_H", 0.5))
    QC_BLOCK_SEC = float(getattr(_pc, "QC_BLOCK_SEC", 400.0))
    QC_FINE_BANDS = tuple(getattr(_pc, "QC_FINE_BANDS",
                                  ((0.030, 0.040), (0.040, 0.060),
                                   (0.060, 0.080))))
    QC_OUT_RATE = float(getattr(_pc, "QC_OUT_RATE", 20.0))
    QC_RATE_IN = float(getattr(_pc, "QC_RATE_IN", 100.0))
    TIME_FORMAT = str(getattr(_pc, "TIME_FORMAT", "%Y/%m/%d %H:%M:%S"))
except Exception:
    QC_BAND = (0.03, 0.08)
    QC_THRESHOLD = 3.0
    QC_MIN_DURATION_H = 0.5
    QC_BLOCK_SEC = 400.0
    QC_FINE_BANDS = ((0.030, 0.040), (0.040, 0.060), (0.060, 0.080))
    QC_OUT_RATE = 20.0
    QC_RATE_IN = 100.0
    TIME_FORMAT = "%Y/%m/%d %H:%M:%S"


import argparse
import glob
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

try:
    from scipy.signal import welch
except ImportError:
    sys.exit("需要 scipy：pip install scipy")

import laser_to_displacement as l2d

try:
    import pipeline_config as _pc
    _DEF_RAW_A = getattr(_pc, "RAW_A_DIR", os.path.join(_pc.ROOT, "raw_a"))
    _DEF_OUT = _pc.OUT_DIR
    _RATE = float(getattr(_pc, "ASD_RATE_HZ", 20.0))
    _YEAR = _pc.YEAR
except Exception:
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _DEF_RAW_A = os.path.join(_ROOT, "raw_a")
    _DEF_OUT = os.path.join(_ROOT, "pipeline_out")
    _RATE, _YEAR = 20.0, 2026


def setup_cjk():
    for nm in ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
               "WenQuanYi Micro Hei", "Microsoft YaHei", "SimSun", "SimHei"]:
        if nm in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [nm] + \
                plt.rcParams["font.sans-serif"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True,
                         "grid.alpha": 0.3})


def fmt(epoch):
    return datetime.fromtimestamp(epoch).strftime(TIME_FORMAT)


def load_raw_a(folder, year):
    files = sorted(glob.glob(os.path.join(folder, "*.txt")))
    if not files:
        raise SystemExit("[错误] %s 里没有 *.txt" % folder)
    t0 = None
    parts, blocks = [], []
    for p in files:
        ts = l2d.parse_start_time(p, year)
        if ts is None:
            print("  [跳过] 文件名里没有 MMDD-HHMMSS: %s"
                  % os.path.basename(p))
            continue
        d = np.loadtxt(p, comments="#", ndmin=2)
        if d.size == 0:
            continue
        if d.shape[1] >= 2:
            rel, val = d[:, 0], d[:, 1]
            tt = ts + rel
        else:
            val = d[:, 0]
            tt = ts + np.arange(val.size) / _RATE
        if t0 is None or tt[0] < t0:
            t0 = float(tt[0])
        parts.append((tt, val.astype(float)))
        blocks.append((float(ts), os.path.basename(p), int(val.size)))
    if not parts:
        raise SystemExit("[错误] %s 里没有可读的数据" % folder)
    order = np.argsort([p[0][0] for p in parts])
    tt = np.concatenate([parts[i][0] for i in order])
    vv = np.concatenate([parts[i][1] for i in order])
    o = np.argsort(tt, kind="stable")
    tt, vv = tt[o], vv[o]
    keep = np.concatenate([[True], np.diff(tt) > 1e-9])
    return tt[keep], vv[keep], sorted(blocks)


def load_series(path):
    d = np.loadtxt(path, comments="#", ndmin=2)
    if d.ndim == 1:
        d = d.reshape(-1, 1)
    if d.shape[1] >= 2:
        return d[:, 0].astype(float), d[:, 1].astype(float), []
    return (np.arange(d.shape[0]) / _RATE, d[:, 0].astype(float), [])


def band_power_vs_time(x, fs, band, win_sec, overlap, verbose=True):
    lo, hi = band
    nperseg = int(round(win_sec * fs))
    nperseg = max(16, min(nperseg, x.size))
    step = max(1, int(round(nperseg * (1.0 - overlap))))
    n = (x.size - nperseg) // step + 1
    if n < 1:
        n, step = 1, 1

    win = np.hanning(nperseg)
    norm = fs * float(np.sum(win ** 2))
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)
    df = freqs[1] - freqs[0] if freqs.size > 1 else 1.0
    m = (freqs >= lo) & (freqs <= hi)
    if not m.any():
        raise SystemExit("[错误] 频带 %.4g-%.4g Hz 不在 0-%.4g Hz 内"
                         % (lo, hi, fs / 2))

    tt = np.arange(nperseg) / fs
    ttm = tt.mean()
    den = float(((tt - ttm) ** 2).sum()) or 1.0

    times = np.empty(n)
    power = np.empty(n)
    if verbose and n > 2000:
        print("  （共 %d 个窗口，正在算 ...）" % n)
    for i in range(n):
        s0 = i * step
        seg = x[s0:s0 + nperseg]
        seg = seg - seg.mean()
        slope = float(((tt - ttm) * seg).sum()) / den
        seg = seg - slope * (tt - ttm)
        spec = np.abs(np.fft.rfft(seg * win)) ** 2 / norm
        power[i] = float(spec[m].sum()) * df
        times[i] = (s0 + nperseg / 2.0) / fs
    return times, power


def drill_windows(laser_dir, year, centers, half, out_png, max_rows=4):
    files = []
    for p in sorted(glob.glob(os.path.join(laser_dir, "*.txt"))):
        ts = l2d.parse_start_time(p, year)
        if ts is not None:
            files.append((ts, p))
    files.sort()
    if not files:
        print("  [跳过下钻] %s 里没有可识别的激光文件" % laser_dir)
        return []

    rows, report = [], []
    for tc in centers[:max_rows]:
        sel = [f for f in files if f[0] <= tc + half and
               f[0] + 200 >= tc - half]
        if not sel:
            continue
        ts, vs, rs = [], [], []
        for t0, path in sel:
            t, ratio = l2d.read_laser_file(path)
            if t is None:
                continue
            try:
                m = np.loadtxt(path, ndmin=2)
            except Exception:
                continue
            ts.append(t0 + m[:, 0])
            vs.append(m[:, 2])
            rs.append(m[:, 1])
        if not ts:
            continue
        tt = np.concatenate(ts)
        sig = np.concatenate(vs)
        ref = np.concatenate(rs)
        o = np.argsort(tt)
        tt, sig, ref = tt[o], sig[o], ref[o]
        m = np.abs(tt - tc) <= half
        if m.sum() < 100:
            continue
        t_w, s_w, r_w = tt[m], sig[m], ref[m]
        rat_w = s_w / r_w
        info = dict(t=t_w, sig=s_w, ref=r_w, ratio=rat_w, tc=tc)
        for nm, arr in (("I_ref", r_w), ("I_sig", s_w), ("ratio", rat_w)):
            med = float(np.median(arr))
            dev = float(np.max(np.abs(arr - med)) / (abs(med) or 1.0))
            info[nm + "_dev"] = dev
        info["sig_step"] = float(np.median(s_w[len(s_w) // 2:]) -
                                 np.median(s_w[:len(s_w) // 2]))
        info["ref_step"] = float(np.median(r_w[len(r_w) // 2:]) -
                                 np.median(r_w[:len(r_w) // 2]))
        rows.append(info)

    if not rows:
        print("  [下钻] 没找到对应的激光数据")
        return rows

    print("\n[5] 下钻到原始 100 Hz 激光数据（看异常来自哪里）")
    print("     %-21s %10s %10s %10s %11s %11s"
          % ("窗口中心", "I_ref偏", "I_sig偏", "ratio偏", "I_sig阶跃", "I_ref阶跃"))
    for r in rows:
        print("     %-21s %10.4f %10.4f %10.4f %11.2e %11.2e"
              % (fmt(r["tc"]), r["I_ref_dev"], r["I_sig_dev"], r["ratio_dev"],
                 r["sig_step"], r["ref_step"]))
    print("     判读：I_ref 相对偏大 -> 参考功率问题；"
          "I_sig 偏大而 I_ref 正常 -> 振子/采集问题")

    if out_png and rows:
        nrow = len(rows)
        fig, ax = plt.subplots(nrow, 3, figsize=(15, 3.4 * nrow), squeeze=False)
        for i, r in enumerate(rows):
            hh = (r["t"] - r["tc"]) / 60.0
            for j, (nm, arr, col) in enumerate(
                    [("I_ref", r["ref"], "#2ca02c"),
                     ("I_sig", r["sig"], "#1f6fb4"),
                     ("ratio = I_sig/I_ref", r["ratio"], "#d95f02")]):
                a = ax[i][j]
                a.plot(hh, arr, lw=0.5, color=col)
                a.set_ylabel(nm)
                if i == 0:
                    a.set_title(nm)
                if i == nrow - 1:
                    a.set_xlabel("相对窗口中心 / min")
                a.set_title("%s   %s" % (nm, fmt(r["tc"])), fontsize=9)
        fig.suptitle("异常窗口的原始激光信号（100 Hz）", fontsize=12, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        fig.savefig(out_png, dpi=135)
        plt.close(fig)
    return rows


def runs_of(mask, min_len=1):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[brk + 1]])
    ends = np.concatenate([idx[brk] + 1, [idx[-1] + 1]])
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_len]


def band_power_from_laser(laser_dir, coeff_path, curve_path, year, band,
                          block=400.0, out_rate=20.0, rate_in=100.0,
                          hours=0.0, detrend="linear",
                          fine_step=0.0, fine_bands=()):
    import glob
    import laser_to_displacement as l2d
    from scipy.signal import welch

    a_poly, meta = l2d.load_poly(coeff_path)
    x_lo, x_hi = l2d.load_x_range(curve_path)
    lut = l2d.build_lut(a_poly, x_lo, x_hi)
    w0_2 = (2.0 * np.pi * float(meta.get("f0", 1.8))) ** 2

    files = []
    for p in sorted(glob.glob(os.path.join(laser_dir, "*.txt"))):
        ts = l2d.parse_start_time(p, year)
        if ts is not None:
            files.append((ts, p))
    files.sort()
    if not files:
        raise SystemExit("[错误] %s 里没有可识别的 laser 文件" % laser_dir)
    if hours > 0:
        t_end = files[0][0] + hours * 3600.0
        files = [f for f in files if f[0] <= t_end]

    dec = max(1, int(round(rate_in / out_rate))) if out_rate > 0 else 1
    fs = rate_in / dec
    npg = int(round(block * fs))
    t_first = files[0][0]

    chunks = []
    carry_raw = np.empty(0)
    for t0, path in files:
        try:
            m = np.loadtxt(path, ndmin=2)
        except Exception:
            continue
        if m.size == 0 or m.shape[1] < 3:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            I = m[:, 2] / m[:, 1]
        ok = np.isfinite(I)
        if not ok.all():
            I = I[ok]
            if I.size == 0:
                continue
        data = np.concatenate([carry_raw, I]) if carry_raw.size else I
        nd = data.size // dec
        if nd == 0:
            carry_raw = data
            continue
        chunks.append(data[:nd * dec].reshape(-1, dec).mean(axis=1)
                      if dec > 1 else data[:nd].copy())
        carry_raw = data[nd * dec:].copy()
    if not chunks:
        raise SystemExit("[错误] 一块完整数据都没有")
    x = np.concatenate(chunks)
    del chunks

    T, BP, PSD, XM, KK = [], [], [], [], []
    TS, AS = [], []
    n_done = 0
    nb = x.size // npg
    for b in range(nb):
        seg = x[b * npg:(b + 1) * npg]
        f, pI = welch(seg, fs=fs, nperseg=npg, noverlap=0,
                      detrend=detrend, window="hann",
                      scaling="density")
        mean_I = float(seg.mean())
        xm = float(l2d.invert_ratio(a_poly, np.array([mean_I]), lut)[0])
        k = float(l2d.poly_deriv(a_poly, np.array([xm]))[0])
        if not np.isfinite(k) or abs(k) < 1e-12:
            n_done += npg
            continue
        pa = np.maximum(pI, 0.0) / (k * k) * w0_2 ** 2 / 100.0
        PSD.append(pa.astype(np.float32))
        sel = (f >= band[0]) & (f <= band[1])
        df = float(f[1] - f[0]) if f.size > 1 else 1.0
        BP.append(float(pa[sel].sum() * df))
        T.append(t_first + (n_done + npg / 2.0) / fs)
        XM.append(xm)
        KK.append(k)
        ts_seg = (t_first + (n_done + np.arange(npg)) / fs)
        a_seg = (xm + (seg - mean_I) / k) * w0_2 / 10.0
        TS.append(ts_seg)
        AS.append(a_seg.astype(np.float32))
        n_done += npg

    if not BP:
        raise SystemExit("[错误] 一块完整数据都没有")
    ts = np.concatenate(TS) if TS else np.array([])
    av = np.concatenate(AS) if AS else np.array([])

    fine = None
    if fine_step and fine_step > 0:
        nst = max(1, int(round(float(fine_step) * fs)))
        keys = [tuple(band)] + [tuple(b) for b in fine_bands]
        acc = {k: [] for k in keys}
        tf = []
        s0 = 0
        while s0 + npg <= x.size:
            seg = x[s0:s0 + npg]
            f2, pI2 = welch(seg, fs=fs, nperseg=npg, noverlap=0,
                            detrend=detrend, window="hann",
                            scaling="density")
            mean_I = float(seg.mean())
            xm2 = float(l2d.invert_ratio(a_poly, np.array([mean_I]), lut)[0])
            k2 = float(l2d.poly_deriv(a_poly, np.array([xm2]))[0])
            if np.isfinite(k2) and abs(k2) >= 1e-12:
                pa2 = np.maximum(pI2, 0.0) / (k2 * k2) * w0_2 ** 2 / 100.0
                df2 = float(f2[1] - f2[0]) if f2.size > 1 else 1.0
                for kk_ in keys:
                    s2 = (f2 >= kk_[0]) & (f2 <= kk_[1])
                    acc[kk_].append(float(pa2[s2].sum() * df2))
                tf.append(t_first + (s0 + npg / 2.0) / fs)
            s0 += nst
        if tf:
            fine = (np.array(tf),
                    {kk_: np.array(v) for kk_, v in acc.items()})
        print("   细步长   : 段长 %.0f s、每 %.0f s 一段 -> %d 段"
              % (block, fine_step, len(tf)))

    return (np.array(T), np.array(BP), np.stack(PSD), np.array(XM),
            np.array(KK), f, ts, av, fine)


def merge_flag_runs(flag):
    runs = []
    i, n = 0, len(flag)
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flag[j + 1]:
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def running_median(y, win):
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y
    win = int(win)
    if win <= 1 or win >= y.size:
        return np.full(y.size, float(np.median(y)))
    if win % 2 == 0:
        win += 1
    half = win // 2
    yp = np.pad(y, half, mode="edge")
    sw = np.lib.stride_tricks.sliding_window_view(yp, win)
    return np.median(sw, axis=1)


def band_power_on_runs(t, x, fs, band, win_sec, overlap, good):
    segs = runs_of(good, min_len=int(win_sec * fs))
    T, P = [], []
    for i0, i1 in segs:
        tb, pb = band_power_vs_time(x[i0:i1], fs, band, win_sec, overlap,
                                    verbose=False)
        if tb.size:
            T.append(t[i0] + tb)
            P.append(pb)
    if not T:
        return np.array([]), np.array([])
    return np.concatenate(T), np.concatenate(P)


def median_asd(x, fs, nperseg):
    nperseg = max(16, min(int(nperseg), x.size))
    f, p = welch(x, fs=fs, nperseg=nperseg,
                 noverlap=0 if nperseg >= x.size else nperseg // 2,
                 detrend="linear", window="hann", scaling="density")
    return f, np.sqrt(np.maximum(p, 0.0))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="数据体检：找出某个频带鼓包是哪段时间造成的")
    ap.add_argument("--raw-a", default=_DEF_RAW_A, help="raw_a 目录")
    ap.add_argument("--data", default=None,
                    help="也可以直接读一个两列时序文件(t, a)")
    ap.add_argument("--out", default=_DEF_OUT)
    ap.add_argument("--band", type=float, nargs=2, default=list(QC_BAND),
                    help="要检查的频带 Hz（默认 0.03 0.08，主微震）")
    ap.add_argument("--win", type=float, default=600.0,
                    help="滑窗长度（秒），默认 600")
    ap.add_argument("--overlap", type=float, default=0.75,
                    help="滑窗重叠比例，默认 0.75")
    ap.add_argument("--threshold", type=float, default=QC_THRESHOLD,
                    help="频带能量超过全段中位多少倍就算异常，默认 3")
    ap.add_argument("--top", type=int, default=10, help="列出前几个异常窗口")
    ap.add_argument("--catalog", default=None,
                    help="地震目录：本地文件或网址，填 auto 用国家地震科学数据"
                         "中心的最新地震列表；会在图上标出事件时刻，"
                         "并给每个异常窗口标注最近的目录事件")
    ap.add_argument("--mag-col", type=int, default=None,
                    help="目录里震级是第几列（1 开始），默认自动猜")
    ap.add_argument("--label-min-mag", type=float, default=4.0,
                    help="图上给多大的地震标震级，默认 4.0（0=全标）")
    ap.add_argument("--source", choices=["laser", "raw_a"], default="laser",
                    help="体检数据从哪来：laser（默认）= 从原始 laser 的 "
                         "I_raw 逐块算：PSD_I / f'(x_mean)^2 * w0^2 -> 加速度 "
                         "PSD，频带能量就是它的积分（和 asd_new.py 同一套）；"
                         "raw_a = 读旧的 raw_a/ 目录")
    ap.add_argument("--coeff", default=None, help="calib_coefficients_*.json")
    ap.add_argument("--curve", default=None, help="calib_curve_*.csv")
    ap.add_argument("--block", type=float, default=QC_BLOCK_SEC,
                    help="laser 模式下每块多少秒，默认 400")
    ap.add_argument("--out-rate", type=float, default=QC_OUT_RATE,
                    help="laser 模式下重采样到多少 Hz，默认 20")
    ap.add_argument("--min-duration", type=float, default=QC_MIN_DURATION_H,
                    help="合并后持续多久以上的异常才剔除（小时），"
                         "默认 %.2f；0 = 不筛" % QC_MIN_DURATION_H)
    ap.add_argument("--rate-in", type=float, default=QC_RATE_IN,
                    help="laser 原始的采样率，默认 100 Hz")
    ap.add_argument("--hours", type=float, default=0.0,
                    help="laser 模式下只取前 N 小时")
    ap.add_argument("--drill", type=int, default=0,
                    help="对最异常的 N 个窗口下钻到原始 100 Hz 激光数据，"
                         "看异常是 I_ref 还是 I_sig 引起的（0=不做）")
    ap.add_argument("--drill-half", type=float, default=600.0,
                    help="下钻时窗口中心前后各取多少秒，默认 600")
    ap.add_argument("--laser", default=None,
                    help="激光原始目录（laser 模式与下钻都用）"
                         "（默认 pipeline_config.LASER_DIR）")
    ap.add_argument("--rate", type=float, default=_RATE)
    ap.add_argument("--year", type=int, default=_YEAR)
    ap.add_argument("--psd-step", type=float, default=0.0,
                    help="额外输出一份细时间步长的频带能量：段长仍用 "
                         "--block（频率分辨率不变），但每这么多秒取一段，"
                         "写到 <out>/qc_band_power_fine.csv。0 = 不输出。"
                         "给尾波 / 衰减分析用")
    ap.add_argument("--fine-bands", type=str,
                    default=" ".join("%.4f-%.4f" % (b[0], b[1])
                                     for b in (QC_FINE_BANDS
                                               if QC_FINE_BANDS else ())),
                    help="细步长 CSV 里额外要的输出子带，空格分隔")
    ap.add_argument("--save-psd", dest="save_psd", action="store_true",
                    default=True,
                    help="把逐块 PSD 存成 <out>/qc_psd_blocks.npz，"
                         "给 earthquake_study.py 复用（默认开）")
    ap.add_argument("--no-save-psd", dest="save_psd", action="store_false",
                    help="不存 PSD 缓存")
    a = ap.parse_args(argv)
    _raw_fb = str(a.fine_bands or "")
    a.fine_bands = []
    for _tok in _raw_fb.split():
        try:
            _lo, _hi = _tok.replace(":", "-").split("-")
            a.fine_bands.append((float(_lo), float(_hi)))
        except ValueError:
            pass
    a.from_laser = (a.source == "laser")
    if a.laser is None:
        try:
            import pipeline_config as _pc2
            a.laser = _pc2.LASER_DIR
        except Exception:
            a.laser = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "laser")
    os.makedirs(a.out, exist_ok=True)
    setup_cjk()

    lo, hi = a.band
    print("=" * 74)
    print("数据体检（默认从原始 I_raw 逐块算）" if a.from_laser
          else "原始数据体检")
    print("=" * 74)

    PSD_from_laser = None
    f_laser = None
    if a.from_laser:
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(here)
        def _pick(explicit, *cands):
            if explicit:
                return explicit
            for c in cands:
                if c and os.path.exists(c):
                    return c
            return cands[0]

        cf = _pick(a.coeff,
                   os.path.join(a.out, "calib_coefficients_100s.json"),
                   os.path.join(root, "pipeline_out",
                                "calib_coefficients_100s.json"),
                   os.path.join(root, "calib_coefficients_100s.json"))
        cv = _pick(a.curve,
                   os.path.join(a.out, "calib_curve_100s.csv"),
                   os.path.join(root, "pipeline_out",
                                "calib_curve_100s.csv"),
                   os.path.join(root, "calib_curve_100s.csv"))
        la = a.laser
        if la is None:
            try:
                import pipeline_config as _pc
                la = _pc.LASER_DIR
            except Exception:
                la = os.path.join(root, "laser")
        print("\n[方法] 从 I_raw 逐块算加速度 PSD")
        print("   laser    : %s" % la)
        print("   标定     : %s" % os.path.basename(cf))
        print("   重采样   : %g -> %g Hz    每块 %.0f s"
              % (a.rate_in, a.out_rate, a.block))
        (tb_l, pb_l, PSD_from_laser, xm_l, kk_l, f_laser, tt, vv,
         fine_laser) = band_power_from_laser(
             la, cf, cv, a.year, a.band,
             block=a.block, out_rate=a.out_rate,
             rate_in=a.rate_in, hours=a.hours,
             fine_step=getattr(a, "psd_step", 0.0),
             fine_bands=getattr(a, "fine_bands", ()))
        print("   有效块   : %d 块   x_mean %.1f .. %.1f nm   "
              "f'(x) 跨度 %.3f 倍"
              % (tb_l.size, xm_l.min(), xm_l.max(),
                 abs(kk_l).max() / abs(kk_l).min()))
        src = "%s (I_raw, per-block)" % la
        fs = a.out_rate
        blocks = None
        if a.save_psd:
            _psd_path = os.path.join(a.out, "qc_psd_blocks.npz")
            try:
                np.savez(_psd_path, f=f_laser, t_s=tb_l, psd=PSD_from_laser,
                         x_mean=xm_l, k=kk_l,
                         block_sec=np.float64(a.block),
                         out_rate=np.float64(a.out_rate),
                         band=np.array(a.band, dtype=float))
                print("   PSD 缓存 : %s  (%.1f MB)"
                      % (_psd_path, os.path.getsize(_psd_path) / 1e6))
            except Exception as exc:
                print("   [警告] PSD 缓存写不进去：%s" % exc)
        if fine_laser is not None:
            tf, cols = fine_laser
            full = cols[tuple(a.band)] if tuple(a.band) in cols else None
            med = float(np.median(full)) if full is not None else 1.0
            fpath = os.path.join(a.out, "qc_band_power_fine.csv")
            try:
                with open(fpath, "w", encoding="utf-8") as fh:
                    fh.write("# 细时间步长的频带能量（尾波 / 衰减分析用）\n")
                    fh.write("# segment = %.0f s, step = %.0f s, "
                             "out_rate = %g Hz\n"
                             % (a.block, a.psd_step, a.out_rate))
                    fh.write("# 段长没变，所以频率分辨率和 "
                             "qc_band_power.csv 一致；只是时间更密\n")
                    hdr = ["t_s", "t_abs", "band_power_uGal2", "ratio"]
                    for b in a.fine_bands:
                        hdr.append("E_%.4f_%.4f" % (b[0], b[1]))
                    fh.write(",".join(hdr) + "\n")
                    for i in range(tf.size):
                        row = ["%.3f" % tf[i], fmt(tf[i])]
                        b0 = float(full[i]) if full is not None else float("nan")
                        row += ["%.8g" % b0,
                                "%.6g" % (b0 / med if med else float("nan"))]
                        for b in a.fine_bands:
                            v = cols.get(tuple(b))
                            row.append("" if v is None else "%.8g" % v[i])
                        fh.write(",".join(row) + "\n")
                print("   细步长CSV: %s  (%d 行, %.2f MB)"
                      % (fpath, tf.size, os.path.getsize(fpath) / 1e6))
            except Exception as exc:
                print("   [警告] 细步长 CSV 写不进去：%s" % exc)
        tb_l = tb_l - float(tt[0])
    elif a.data:
        tt, vv, blocks = load_series(a.data)
        src = a.data
    else:
        tt, vv, blocks = load_raw_a(a.raw_a, a.year)
        src = a.raw_a
    fs = a.out_rate if a.from_laser else a.rate
    t0 = float(tt[0])
    h = (tt - t0) / 3600.0

    print("\n[1] 时域体检")
    print("  来源     : %s" % src)
    print("  区间     : %s .. %s" % (fmt(tt[0]), fmt(tt[-1])))
    print("  样本     : %d 点   %.3f 天   fs=%g Hz"
          % (vv.size, (tt[-1] - tt[0]) / 86400.0, fs))
    print("  幅值     : %.3f .. %.3f µGal   中位 %.3f   σ %.3f"
          % (vv.min(), vv.max(), np.median(vv), vv.std()))
    nan = int(np.count_nonzero(~np.isfinite(vv)))
    print("  nan      : %d 个%s" % (nan, "" if nan else "  ✓"))
    dt = np.diff(tt)
    if dt.size:
        print("  采样间隔 : 中位 %.4g s  最大 %.4g s%s"
              % (np.median(dt), dt.max(),
                 "  [注意] 有缺口" if dt.max() > 1.6 / fs else ""))
    med = float(np.median(vv))
    mad = float(np.median(np.abs(vv - med))) or 1e-12
    z = np.abs(vv - med) / (1.4826 * mad)
    n_sp = int(np.count_nonzero(z > 8))
    print("  尖峰     : |a-med| > 8σ_MAD 的点 %d 个 (%.4f%%)"
          % (n_sp, 100.0 * n_sp / vv.size))

    events = []
    if a.catalog:
        import eqcatalog
        src = eqcatalog.CENC_URL if a.catalog.strip().lower() == "auto" \
            else a.catalog
        events = eqcatalog.load_catalog(src, a.mag_col)

    print("\n[2] 频带 %.4g - %.4g Hz 的能量随时间变化" % (lo, hi))
    v = vv.copy()
    if nan:
        idx = np.arange(v.size)
        good = np.isfinite(v)
        v[~good] = np.interp(idx[~good], idx[good], v[good])
    win_used = a.block if a.from_laser else a.win
    if a.from_laser:
        tb, pb = tb_l, pb_l
        print("  说明     : 频带能量 = ∫ PSD_I(f)/f'(x_mean)²·w0² df，"
              "逐块算（%d 块，每块 %.0f s）" % (tb.size, a.block))
    else:
        tb, pb = band_power_vs_time(v, fs, (lo, hi), a.win, a.overlap)
    tb_abs = t0 + tb

    def blk_edge(c):
        half = win_used / 2.0
        return (c - half, c + half) if a.from_laser else (c, c + win_used)

    p_med = float(np.median(pb))
    ratio = pb / p_med if p_med > 0 else np.ones_like(pb)
    flag = ratio > a.threshold
    n_win = pb.size
    if a.from_laser:
        print("  每块     : %.0f s（%d 块，逐块算）" % (a.block, tb.size))
    else:
        print("  滑窗     : %.0f s，重叠 %.0f%%，共 %d 个窗口"
              % (a.win, 100 * a.overlap, n_win))
    print("  能量中位 : %.4g µGal²" % p_med)
    print("  能量范围 : %.3g .. %.3g µGal²   (最大/中位 = %.1f)"
          % (pb.min(), pb.max(), pb.max() / p_med if p_med else np.nan))
    print("  超阈值   : %d / %d 个窗口 (%.1f%%) 超过中位的 %.1f 倍"
          % (int(flag.sum()), n_win, 100.0 * flag.sum() / n_win, a.threshold))

    p90 = float(np.percentile(ratio, 90))
    p50 = float(np.percentile(ratio, 50))
    uneven = (p90 / p50) if p50 > 0 else 1.0
    print("  均匀性   : 比值 P50=%.2f  P90=%.2f  (P90/P50=%.2f)"
          % (p50, p90, uneven))

    order = np.argsort(-ratio)[:max(a.top, 1)]
    print("\n  最异常的 %d 个窗口：" % len(order))
    head = "     %-21s %-21s %10s %8s %9s"
    args_h = ["起始", "结束", "能量", "比值", "窗内峰值f"]
    if events:
        head += "   %s"
        args_h.append("最近目录事件")
    print(head % tuple(args_h))
    rows = []
    for k in order:
        s0, s1 = blk_edge(tb[k])
        i0 = max(0, int(s0 * fs))
        i1 = min(v.size, int(s1 * fs))
        seg = v[i0:i1]
        pk = float("nan")
        if seg.size > 32:
            nperseg = min(256, seg.size)
            fs_seg, ps = welch(seg, fs=fs, nperseg=nperseg, detrend="linear",
                               window="hann", scaling="density")
            m = (fs_seg >= lo) & (fs_seg <= hi)
            if m.any():
                pk = float(fs_seg[m][int(np.argmax(ps[m]))])
        near = ""
        if events:
            tc_mid = tb_abs[k]
            ev = min(events, key=lambda e: abs(e[0] - tc_mid))
            dt = tc_mid - ev[0]
            near = "%s %s  %+.0f min" % (
                fmt(ev[0]), ("M%.1f" % ev[1]) if ev[1] is not None else "M?",
                dt / 60.0)
        w_a, w_b = blk_edge(tb_abs[k])
        print("     %-21s %-21s %10.4g %8.2f %9.4f   %s"
              % (fmt(w_a), fmt(w_b), pb[k],
                 ratio[k], pk, near))
        rows.append((tb_abs[k], pb[k], ratio[k], pk))

    print("\n[3] 逐文件频带能量（--source raw_a 时每个文件一段；"
          "laser 模式按 QC_BLOCK_SEC 分块）")
    file_rows = []
    if blocks:
        per = int(round(a.win))
        for ts, name, n in blocks:
            i0 = int(np.searchsorted(tt, ts))
            i1 = int(np.searchsorted(tt, ts + n / fs))
            seg = v[i0:i1]
            if seg.size < 64:
                continue
            fseg, pseg = welch(seg, fs=fs, nperseg=min(4096, seg.size),
                               detrend="linear", window="hann",
                               scaling="density")
            m = (fseg >= lo) & (fseg <= hi)
            bp = float((pseg[m] * (fseg[1] - fseg[0])).sum()) if m.any() else 0.0
            file_rows.append((ts, name, seg.size, bp, float(seg.std())))
        if file_rows:
            bps = np.array([r[3] for r in file_rows])
            base = float(np.median(bps)) or 1.0
            file_rows.sort(key=lambda r: -r[3] / base)
            print("     %-22s %-21s %9s %8s %9s"
                  % ("文件", "起始时刻", "频带能量", "比值", "σ(µGal)"))
            for ts, name, n, bp, sd in file_rows[:a.top]:
                print("     %-22s %-21s %9.4g %8.2f %9.3f"
                      % (name, fmt(ts), bp, bp / base, sd))
            print("     ... 共 %d 个文件，中位频带能量 %.4g"
                  % (len(file_rows), base))

    print("\n[4] 结论")
    if uneven < 1.6 and flag.sum() <= 0.02 * n_win:
        verdict = ("整个时段该频带能量很均匀（P90/P50=%.2f），"
                   "没有局部异常。\n"
                   "        -> 这个峰是**真实的背景噪声**（%.4g-%.4g Hz 是"
                   "主微震band，海洋波浪引起的，全球台站都有）。"
                   % (uneven, lo, hi))
    else:
        worst = rows[0] if rows else None
        verdict = ("该频带能量在不同时段差别明显（P90/P50=%.2f，"
                   "%d 个窗口超阈值）。" % (uneven, int(flag.sum())))
        if worst:
            verdict += ("\n        -> 最异常的一段在 %s 前后"
                        "（能量是中位的 %.1f 倍），先查这段时间的数据。"
                        % (fmt(worst[0]), worst[2]))
    if events and rows:
        near = []
        for ts, _bp, _rt, _pk in rows:
            tc_mid = ts if a.from_laser else ts + a.win / 2.0
            ev = min(events, key=lambda e: abs(e[0] - tc_mid))
            near.append(abs(ev[0] - tc_mid) / 60.0)
        med_dt = float(np.median(near))
        print("  对照目录 : 最异常的 %d 个窗口，与最近地震事件的时间差"
              "中位 %.1f min" % (len(rows), med_dt))
        print("             对得上 -> 就是地震；对不上的那些要单独查"
              "（用 --drill 看是 I_ref 还是 I_sig）")
    print("  " + verdict)

    def win_span(k):
        return blk_edge(tb_abs[k])

    runs = merge_flag_runs(flag)
    min_sec = max(a.min_duration, 0.0) * 3600.0
    spans = []
    dropped = []
    for i0, i1 in runs:
        t_a = win_span(i0)[0]
        t_b = win_span(i1)[1]
        (spans if (t_b - t_a) >= min_sec else dropped).append(
            (t_a, t_b, i0, i1))
    print("\n[剔除判定] 超阈值窗口 %d 个 -> 合并成 %d 段连续异常"
          % (int(flag.sum()), len(runs)))
    if a.min_duration > 0:
        print("           持续时间 >= %.2f h 的留下 %d 段；"
              "不足的被丢掉 %d 段（孤立脉冲，不必剔）"
              % (a.min_duration, len(spans), len(dropped)))
        for t_a, t_b, i0, i1 in dropped[:6]:
            print("             丢掉 %s .. %s  （%.1f min）"
                  % (fmt(t_a), fmt(t_b), (t_b - t_a) / 60.0))
        if len(dropped) > 6:
            print("             ...（共 %d 段）" % len(dropped))
    else:
        print("           未做时长筛选（--min-duration 0）")
    tot_keep = sum(b - x for x, b, _i, _j in spans)
    print("           最终剔除 %d 段，合计 %.2f h（占记录 %.1f%%）"
          % (len(spans), tot_keep / 3600.0,
             100.0 * tot_keep / max(tb_abs[-1] + win_used - tb_abs[0], 1)))

    if a.drill > 0:
        drill_png = os.path.join(a.out, "fig_qc_drill.png")
        drill_windows(a.laser, a.year, [r[0] for r in rows],
                      a.drill_half, drill_png, max_rows=int(a.drill))
        print("  [图] %s" % drill_png)

    pb_csv = os.path.join(a.out, "qc_band_power.csv")
    with open(pb_csv, "w", encoding="utf-8") as f:
        f.write("# band-power vs time, unit uGal^2\n")
        if a.from_laser:
            f.write("# band = %.6g .. %.6g Hz, block = %.1f s "
                    "(non-overlapping; t_abs is the BLOCK CENTER)\n"
                    % (lo, hi, win_used))
        else:
            f.write("# band = %.6g .. %.6g Hz, window = %.1f s, overlap = %.2f "
                    "(sliding; t_abs is the WINDOW START)\n"
                    % (lo, hi, a.win, a.overlap))
        f.write("# ratio = band_power / median(band_power)\n")
        f.write("t_s,t_abs,band_power_uGal2,ratio,flag\n")
        for k in range(n_win):
            f.write("%.3f,%s,%.8g,%.6g,%d\n"
                    % (tb_abs[k], fmt(tb_abs[k]), pb[k], ratio[k],
                       1 if flag[k] else 0))

    exc_path = os.path.join(a.out, "qc_exclude.txt")
    with open(exc_path, "w", encoding="utf-8") as f:
        f.write("# excluded intervals for asd_new.py --exclude-file\n")
        f.write("# rule: %.4g-%.4g Hz band power > %.1f x median, "
                "merged, duration >= %.2f h\n"
                % (lo, hi, a.threshold, a.min_duration))
        f.write("# window = %.0f s, block = %.0f s\n"
                % (win_used, a.block))
        f.write("# start,end\n")
        for t_a, t_b, _i0, _i1 in spans:
            f.write("%s,%s\n" % (fmt(t_a), fmt(t_b)))
    if spans:
        print("  排除文件 : %s（%d 段合并后的连续时段，"
              "可直接给 asd_new.py --exclude-file）" % (exc_path, len(spans)))
    else:
        print("  排除文件 : %s（没有满足条件的时段，是空文件）" % exc_path)

    uns_path = os.path.join(a.out, "qc_unusual.txt")
    allsp = sorted(list(spans) + list(dropped), key=lambda r: r[0])
    n_kept = len(spans)
    n_drop = len(dropped)
    with open(uns_path, "w", encoding="utf-8") as f:
        f.write("# ALL over-threshold intervals, merged, NO duration filter\n")
        f.write("# for manual review -- use qc_exclude.txt for the pipeline\n")
        f.write("# rule: %.4g-%.4g Hz band power > %.1f x median\n"
                % (lo, hi, a.threshold))
        f.write("# window = %.0f s, block = %.0f s\n" % (win_used, a.block))
        f.write("# total %d interval(s): %d passed the %.2f h duration "
                "filter, %d were dropped\n"
                % (len(allsp), n_kept, a.min_duration, n_drop))
        f.write("# lines under [KEEP] are also in qc_exclude.txt;\n")
        f.write("# lines under [DROP] are here only, for you to eyeball\n")
        f.write("# start,end\n")
        f.write("#\n# ---- [KEEP] duration >= %.2f h (%d) ----\n"
                % (a.min_duration, n_kept))
        for t_a, t_b, _i0, _i1 in allsp:
            if (t_b - t_a) >= min_sec:
                f.write("%s,%s\n" % (fmt(t_a), fmt(t_b)))
        f.write("#\n# ---- [DROP] duration < %.2f h (%d) ----\n"
                % (a.min_duration, n_drop))
        for t_a, t_b, _i0, _i1 in allsp:
            if (t_b - t_a) < min_sec:
                f.write("%s,%s\n" % (fmt(t_a), fmt(t_b)))

    print("  核对文件 : %s（全部 %d 段超阈值时段：%d 段要剔、%d 段太短）"
          % (uns_path, len(allsp), n_kept, n_drop))

    blk_csv = os.path.join(a.out, "qc_blocks.csv")
    if file_rows:
        bps = np.array([r[3] for r in file_rows])
        base = float(np.median(bps)) or 1.0
        with open(blk_csv, "w", encoding="utf-8") as f:
            f.write("# per-file band power, unit uGal^2\n")
            f.write("# band = %.6g .. %.6g Hz\n" % (lo, hi))
            f.write("file,start_abs,n_samples,band_power_uGal2,ratio,std_uGal\n")
            for ts, name, n, bp, sd in sorted(file_rows):
                f.write("%s,%s,%d,%.8g,%.6g,%.6g\n"
                        % (name, fmt(ts), n, bp, bp / base, sd))

    fig, ax = plt.subplots(3, 1, figsize=(13, 13),
                           gridspec_kw=dict(height_ratios=[1.0, 1.0, 1.0]))
    a0 = ax[0]
    a0.plot(h, v, lw=0.3, color="#888888")
    for t_a, t_b, _i0, _i1 in spans:
        a0.axvspan((t_a - t0) / 3600.0, (t_b - t0) / 3600.0,
                   color="red", alpha=0.30, lw=0)
    for t_a, t_b, _i0, _i1 in dropped:
        a0.axvspan((t_a - t0) / 3600.0, (t_b - t0) / 3600.0,
                   color="orange", alpha=0.16, lw=0)
    a0.set_ylabel("a / µGal")
    a0.set_title("(a) 20 Hz 加速度时序（红带 = 要剔除的；"
                 "橙带 = 太短、不剔）")

    a1 = ax[1]
    hh = (tb_abs - t0) / 3600.0
    h_end = hh[-1] + win_used / 3600.0

    for t_a, t_b, _i0, _i1 in spans:
        a1.axvspan((t_a - t0) / 3600.0, (t_b - t0) / 3600.0,
                   color="#d62728", alpha=0.30, lw=0)
    for t_a, t_b, _i0, _i1 in dropped:
        a1.axvspan((t_a - t0) / 3600.0, (t_b - t0) / 3600.0,
                   color="#ff7f0e", alpha=0.18, lw=0)
    n_shade = len(spans)
    a1.semilogy(hh, pb, "-", lw=1.0, color="#1f6fb4", zorder=5)
    a1.axhline(p_med, color="green", ls="--", lw=1.2,
               label="中位 %.4g" % p_med)
    a1.axhline(p_med * a.threshold, color="red", ls="--", lw=1.2,
               label="阈值 ×%.1f（红线以上 = 剔除）" % a.threshold)

    tops = pb.max() * 1.6 if pb.size else 1.0
    n_lab = 0
    for e_t, e_m, _lab in sorted(events):
        if not (t0 - win_used <= e_t <= t0 + (tb_abs[-1] - t0) + win_used):
            continue
        xh = (e_t - t0) / 3600.0
        big = (a.label_min_mag <= 0) or (e_m is None) or \
            (e_m >= a.label_min_mag)
        a1.axvline(xh, color="#7b3294", ls=":", lw=1.1,
                   alpha=0.9 if big else 0.45, zorder=6)
        if big:
            a1.annotate(("M%.1f" % e_m) if e_m is not None else "M?",
                        xy=(xh, tops), xycoords="data", rotation=90,
                        fontsize=7.5, color="#7b3294", ha="center",
                        va="bottom")
            n_lab += 1
    if events:
        a1.plot([], [], color="#7b3294", ls=":", lw=1.1,
                label="地震目录 %d 条（标了 %d 条）" % (len(events), n_lab))
    a1.plot([], [], color="#d62728", alpha=0.35, lw=8,
            label="要剔除的时段 %d 段" % n_shade)
    a1.set_ylim(top=tops)
    a1.set_xlim(0, h_end)
    a1.set_ylabel("频带能量 / µGal²")
    a1.set_xlabel("相对时间 / h")
    a1.set_title("(b) %.4g - %.4g Hz 频带能量随时间（%s）："
                 "红块 = 要剔除的，其余连续段参与 ASD"
                 % (lo, hi,
                    ("每块 %.0f s、块间不重叠、块心定位" % win_used)
                    if a.from_laser else
                    ("%.0f s 滑窗、重叠 %.0f%%" % (a.win, 100 * a.overlap))))
    a1.legend(fontsize=8, loc="upper left", ncol=2)

    a2 = ax[2]
    ks = [int(np.argmax(ratio))] if n_win else [0]
    good = np.flatnonzero((ratio > 0.9) & (ratio < 1.1))
    nperseg = max(256, min(8192, v.size // 8 or 256))
    f_all, s_all = median_asd(v, fs, nperseg)
    a2.loglog(f_all[1:], s_all[1:], "-", lw=1.0, color="#888888",
              label="整段 ASD")
    for k in ks[:3]:
        s0, s1 = blk_edge(tb[k])
        i0 = max(0, int(s0 * fs))
        i1 = min(v.size, int(s1 * fs))
        seg = v[i0:i1]
        if seg.size >= 256:
            fs_g, s_g = median_asd(seg, fs, min(4096, seg.size))
            a2.loglog(fs_g[1:], s_g[1:], "-", lw=1.2, color="#d62728",
                      label="最异常窗口 %s" % fmt(s0))
    a2.axvspan(lo, hi, color="#1f6fb4", alpha=0.12, lw=0)
    a2.set_xlabel("Frequency (Hz)")
    a2.set_ylabel("ASD / (µGal/√Hz)")
    a2.set_title("(c) 最异常窗口的 ASD vs 整段 ASD（蓝带 = 检查的频带）")
    a2.legend(fontsize=9, loc="lower left")

    fig.tight_layout()
    fig_path = os.path.join(a.out, "fig_qc_raw_a.png")
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    txt = os.path.join(a.out, "qc_summary.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("gravimeter QC\n")
        f.write("source   = %s\n" % src)
        f.write("range    = %s .. %s  (%d pts, %.3f d)\n"
                % (fmt(tt[0]), fmt(tt[-1]), tt.size,
                   (tt[-1] - tt[0]) / 86400))
        f.write("band     = %.6g .. %.6g Hz\n" % (lo, hi))
        if a.from_laser:
            f.write("block    = %.1f s (non-overlapping), "
                    "threshold x%.1f\n" % (win_used, a.threshold))
        else:
            f.write("window   = %.1f s, overlap %.2f, threshold x%.1f\n"
                    % (a.win, a.overlap, a.threshold))
        f.write("nan      = %d, spikes(>8 sigma_MAD) = %d\n" % (nan, n_sp))
        f.write("band power: median %.6g, max %.6g, max/median %.2f\n"
                % (p_med, pb.max(), pb.max() / p_med if p_med else np.nan))
        f.write("ratio P50 = %.3f, P90 = %.3f, P90/P50 = %.3f\n"
                % (p50, p90, uneven))
        f.write("flagged  = %d / %d windows\n" % (int(flag.sum()), n_win))
        f.write("verdict  : %s\n" % verdict.replace("\n", " "))
        f.write("\ntop windows:\n")
        for ts, bp, rt, pk in rows:
            wa, wb = blk_edge(ts)
            f.write("  %s .. %s  power %.4g  ratio %.2f  peak f %.4f Hz\n"
                    % (fmt(wa), fmt(wb), bp, rt, pk))

    print("\n" + "=" * 74)
    for q in (pb_csv, blk_csv if file_rows else None, exc_path, txt,
              fig_path):
        if q:
            print("  [√] %s" % q)
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
