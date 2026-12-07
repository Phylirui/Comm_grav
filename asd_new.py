#!/usr/bin/env python3

from __future__ import annotations

import argparse
import glob
import json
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
from dataloader import parse_time_tokens

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import laser_to_displacement as l2d

try:
    from scipy.signal import welch
    from scipy.optimize import curve_fit
except ImportError:
    sys.exit("需要 scipy：pip install scipy")

UGAL_PER_NM_S2 = 0.1
CHUNK = 200000


def _to_epoch(txt):
    txt = str(txt).strip()
    if not txt:
        return None
    try:
        return float(txt)
    except ValueError:
        pass
    val, used, _ = parse_time_tokens(txt.split())
    if used == 0:
        raise SystemExit("[错误] 认不出时间：%r" % txt)
    return float(val)


def parse_exclude(items, path, margin=0.0):
    raw = []
    for it in items or []:
        for part in str(it).split(";"):
            if not part.strip():
                continue
            if "," not in part:
                raise SystemExit('[错误] --exclude 要写成 "起,止"，'
                                 "收到 %r" % part)
            a, b = part.split(",", 1)
            raw.append((_to_epoch(a), _to_epoch(b)))
    if path:
        if not os.path.exists(path):
            raise SystemExit("[错误] 找不到排除文件 %s" % path)
        n = 0
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "," not in line:
                    continue
                a, b = line.split(",", 1)
                raw.append((_to_epoch(a), _to_epoch(b)))
                n += 1
        print("排除文件 : %s（读到 %d 段）" % (path, n))
    out = sorted((a - margin, b + margin) for a, b in raw if b > a)
    return out


def block_hits(t0, t1, spans):
    for a, b in spans:
        if t1 >= a and t0 <= b:
            return True
    return False


def lorentz_asd(f, A, f0, df, C):
    return A / np.sqrt((f0 ** 2 - f ** 2) ** 2 + (f * df) ** 2) + C


def fit_lorentzian(f, y, f_nom, half_width):
    lo, hi = f_nom * (1.0 - half_width), f_nom * (1.0 + half_width)
    m = (f >= lo) & (f <= hi) & np.isfinite(y) & (y > 0)
    out = dict(model="ASD(f) = A/sqrt((f0^2-f^2)^2 + (f*dF)^2) + C",
               nominal_f0_hz=f_nom, fit_window_hz=[float(lo), float(hi)],
               n_points=int(m.sum()), ok=False, reason="",
               f0_hz=f_nom, fwhm_hz=float("nan"), q=float("nan"),
               r2=float("nan"), A=float("nan"), C=float("nan"))
    if m.sum() < 8:
        out["reason"] = "拟合点太少（%d）" % int(m.sum())
        return out
    ff, yy = f[m], y[m]
    A0 = float(np.median(yy) * (f_nom ** 2 - ff[np.argmax(yy)] ** 2))
    p0 = [abs(A0), f_nom, f_nom * 0.15, float(np.median(yy))]
    try:
        popt, _ = curve_fit(lorentz_asd, ff, yy, p0=p0, maxfev=20000)
    except Exception as e:
        out["reason"] = "curve_fit 失败：%s" % e
        return out
    A, f0, df, C = popt
    if not np.isfinite(popt).all() or f0 <= 0 or df <= 0:
        out["reason"] = "拟合参数非法"
        return out
    ss = float(((yy - lorentz_asd(ff, *popt)) ** 2).sum())
    st = float(((yy - yy.mean()) ** 2).sum())
    out.update(ok=True, f0_hz=float(f0), fwhm_hz=float(df),
               q=float(f0 / df), A=float(A), C=float(C),
               r2=float(1.0 - ss / st) if st > 0 else float("nan"))
    return out


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    try:
        import pipeline_config as pc
        d_laser, d_coeff, d_curve, d_out = (pc.LASER_DIR,
                                            os.path.join(pc.OUT_DIR,
                                                "calib_coefficients_100s.json"),
                                            os.path.join(pc.OUT_DIR,
                                                "calib_curve_100s.csv"),
                                            pc.OUT_DIR)
        d_f0, d_year = pc.ASD_NOMINAL_F0, pc.YEAR
        d_half = pc.ASD_FIT_HALF_WIDTH
    except Exception:
        d_laser = os.path.join(root, "laser")
        d_out = os.path.join(root, "pipeline_out")
        d_coeff = os.path.join(d_out, "calib_coefficients_100s.json")
        d_curve = os.path.join(d_out, "calib_curve_100s.csv")
        d_f0, d_year, d_half = 1.8, 2026, 0.35

    ap = argparse.ArgumentParser(
        description="从原始 I_raw 逐块做 ASD，按工作点斜率换算成位移谱")
    ap.add_argument("--laser", default=d_laser)
    ap.add_argument("--coeff", default=d_coeff)
    ap.add_argument("--curve", default=d_curve)
    ap.add_argument("--out", default=d_out)
    ap.add_argument("--block", type=float, default=400.0,
                    help="每块多少秒，默认 400（Δf = 1/400 = 0.0025 Hz）")
    ap.add_argument("--rate", type=float, default=100.0,
                    help="原始采样率，默认 100 Hz")
    ap.add_argument("--out-rate", type=float, default=20.0,
                    help="平均重采样到多少 Hz，默认 20（即 5 点平均，"
                         "谱截止 10 Hz）；0 = 不重采样（谱到 50 Hz）")
    ap.add_argument("--detrend", choices=["none", "constant", "linear"],
                    default="linear",
                    help="每块内部的去趋势方式，默认 linear。"
                         "注意这是**块内**去趋势（去直流和块内斜坡），"
                         "不是去整段的漂移曲线")
    ap.add_argument("--average", choices=["mean", "median"], default="mean",
                    help="跨块怎么平均，默认 mean；median 抗地震离群段")
    ap.add_argument("--hours", type=float, default=0.0,
                    help="只取开头 N 小时，0 = 全部")
    ap.add_argument("--nominal-f0", type=float, default=d_f0)
    ap.add_argument("--fit-half-width", type=float, default=d_half)
    ap.add_argument("--year", type=int, default=d_year)
    ap.add_argument("--x3", default=None,
                    help="100 s 的 data_x3_corrected_<tag>.txt，用于拼接；"
                         "不给就按 pipeline_out/data_x3_corrected_100s.txt 找")
    ap.add_argument("--column-a", default="corrected",
                    help="100 s 支路用哪一列。默认 corrected = 回归输出"
                         "（= 重力仪给出的重力信号，nm/s²，已去漂移）；"
                         "raw_x = 原始位移（nm，**含漂移**，会让最低频虚高）")
    ap.add_argument("--splice", type=float, default=0.0,
                    help="拼接频率，默认 = 100 s 支路的 Nyquist（0.005 Hz）")
    ap.add_argument("--match-overlap", action="store_true",
                    help="按重叠带电平把高频支路整体缩放到低频支路")
    ap.add_argument("--no-splice", action="store_true",
                    help="不做拼接（只画 20 Hz 那条）")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help='要剔除的时间段，写成 "起,止"（可给多段）。'
                         '例：--exclude "2026/10/10 03:00:00,2026/10/10 04:30:00"')
    ap.add_argument("--exclude-file", default=None,
                    help="排除文件，每行 起,止。不给就用 <out>/qc_exclude.txt"
                         "（qc_raw_a.py 产出的那个）；那个文件不存在就自动"
                         "跳过剔除")
    ap.add_argument("--no-exclude-file", action="store_true",
                    help="忽略默认的 qc_exclude.txt（这次不做剔除）")
    ap.add_argument("--exclude-margin", type=float, default=300.0,
                    help="每个剔除段两端各放宽多少秒，默认 300")
    ap.add_argument("--aux-filter", type=float, default=0.0,
                    help="只在算 ASD 低频那条线时，先把环境道低通到这么多 Hz"
                         "（1e-3 = 16.7 min，实测最优）。会把环境道低通版写成"
                         " data_100s_asd_filter.txt，在它上面重跑一次回归，"
                         "回归链本身不受影响。0 = 不滤（默认）")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    if a.no_exclude_file:
        ef = None
    elif a.exclude_file:
        ef = a.exclude_file
        if not os.path.exists(ef):
            sys.exit("[错误] 找不到排除文件 %s" % ef)
    else:
        ef = os.path.join(a.out, "qc_exclude.txt")
        if not os.path.exists(ef):
            print("排除文件 : %s 还不存在（没跑过 qc_raw_a.py），"
                  "这次不做剔除" % ef)
            print("           要先体检就运行：  python script/qc_raw_a.py")
            ef = None
    excl = parse_exclude(a.exclude, ef, a.exclude_margin)
    if excl:
        tot = sum(b - x for x, b in excl)
        print("剔除     : %d 段（各放宽 %.0f s），合计 %.2f h"
              % (len(excl), a.exclude_margin, tot / 3600.0))

    a_poly, meta = l2d.load_poly(a.coeff)
    x_lo, x_hi = l2d.load_x_range(a.curve)
    lut = l2d.build_lut(a_poly, x_lo, x_hi)
    f0_nom = float(meta.get("f0", a.nominal_f0))
    w0_2 = (2.0 * np.pi * f0_nom) ** 2
    print("=" * 72)
    print("原始 I_raw 逐块 ASD -> 位移谱 -> 加速度谱")
    print("=" * 72)
    print("标定     : %s" % os.path.basename(a.coeff))
    print("           曲线 x ∈ [%.2f, %.2f] nm   f0 = %.4f Hz   "
          "w0^2 = %.4f s^-2" % (x_lo, x_hi, f0_nom, w0_2))
    a_str = "  ".join("a%d=%.6g" % (k, a_poly[k]) for k in range(a_poly.size))
    print("           f(x) = %s" % a_str)

    files = []
    for p in sorted(glob.glob(os.path.join(a.laser, "*.txt"))):
        ts = l2d.parse_start_time(p, a.year)
        if ts is not None:
            files.append((ts, p))
    files.sort()
    if not files:
        sys.exit("[错误] %s 里没有可识别的 laser 文件" % a.laser)
    if a.hours > 0:
        t_end = files[0][0] + a.hours * 3600.0
        files = [f for f in files if f[0] <= t_end]
        print("时间窗   : 只取前 %.2f h -> %d 个文件" % (a.hours, len(files)))
    print("原始数据 : %d 个文件，%.2f h"
          % (len(files), len(files) * 100.0 / 3600.0))

    dec = max(1, int(round(a.rate / a.out_rate))) if a.out_rate > 0 else 1
    fs = a.rate / dec
    npg = int(round(a.block * fs))
    if npg < 16:
        sys.exit("[错误] --block %.1f s 太短" % a.block)
    if dec > 1:
        print("重采样   : %g Hz -> %g Hz（%d 点平均），谱截止 %.4g Hz"
              % (a.rate, fs, dec, fs / 2.0))
    else:
        print("重采样   : 不做（谱截止 %.4g Hz）" % (fs / 2.0))
    print("分块     : 每块 %.1f s = %d 点，Δf = %.4g Hz"
          % (a.block, npg, 1.0 / a.block))

    stored = [] if a.average == "median" else None
    sum_psd = np.zeros(npg // 2 + 1)
    nblk = 0
    x_means, ks, t_blk = [], [], []
    outside = 0
    carry_raw = np.empty(0)
    carry_dec = np.empty(0)
    n_done = 0
    n_skip = 0
    t_first = files[0][0]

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
        blk = (data[:nd * dec].reshape(-1, dec).mean(axis=1)
               if dec > 1 else data[:nd])
        carry_raw = data[nd * dec:].copy()
        buf = np.concatenate([carry_dec, blk]) if carry_dec.size else blk
        nb = buf.size // npg
        for b in range(nb):
            seg = buf[b * npg:(b + 1) * npg]
            if excl:
                tc = t_first + (n_done + npg / 2.0) / fs
                if block_hits(tc - a.block / 2.0, tc + a.block / 2.0, excl):
                    n_done += npg
                    n_skip += 1
                    continue
            f, pxx = welch(seg, fs=fs, nperseg=npg, noverlap=0,
                           detrend=a.detrend, window="hann",
                           scaling="density")
            mean_I = float(seg.mean())
            x_mean = float(l2d.invert_ratio(
                a_poly, np.array([mean_I]), lut)[0])
            k = float(l2d.poly_deriv(a_poly, np.array([x_mean]))[0])
            if not np.isfinite(k) or abs(k) < 1e-12:
                continue
            if not (x_lo - l2d.LUT_MARGIN_NM <= x_mean
                    <= x_hi + l2d.LUT_MARGIN_NM):
                outside += 1
            pxx_x = pxx / (k * k)
            if stored is not None:
                stored.append(pxx_x.astype(np.float32))
            sum_psd += pxx_x
            nblk += 1
            x_means.append(x_mean)
            ks.append(k)
            t_blk.append(t_first + (n_done + npg / 2.0) / fs)
            n_done += npg
        carry_dec = buf[nb * npg:].copy()

    if nblk == 0:
        sys.exit("[错误] 一块完整的 %s s 数据都没有" % a.block)
    x_means = np.array(x_means)
    ks = np.array(ks)
    print("有效块   : %d 块（共 %.2f h，每块 %d 点 @ %g Hz）"
          % (nblk, nblk * a.block / 3600.0, npg, fs))
    if n_skip:
        print("           因剔除丢掉 %d 块（%.2f h，占 %.1f%%）"
              % (n_skip, n_skip * a.block / 3600.0,
                 100.0 * n_skip / (n_skip + nblk)))

    k_med = float(np.abs(l2d.poly_deriv(
        a_poly, np.array([np.median(x_means)]))[0]))
    spread = float(np.abs(ks).max() / np.abs(ks).min())
    print("\n[工作点] 这就是漂移在数据里的直接体现：")
    print("   x_mean 范围 : %8.3f .. %8.3f nm（跨度 %.3f nm）"
          % (x_means.min(), x_means.max(), float(np.ptp(x_means))))
    print("   k=f'(x)范围 : %8.3e .. %8.3e 1/nm"
          % (ks.min(), ks.max()))
    print("   最大/最小   : %.2f 倍" % spread)
    print("   若用一个常数 k0=f'(x_median)=%.4e 换算，漂移两端的位移谱"
          "就会差 %.2f 倍 —— 这就是必须逐块取斜率的原因" % (k_med, spread))
    print("   换算系数用到了曲线的 [%.1f, %.1f] nm 段（曲线覆盖 %.1f..%.1f）"
          % (x_means.min(), x_means.max(), x_lo, x_hi))
    if outside:
        print("   [警告] %d 块（%.1f%%）的工作点落在标定曲线+余量之外，"
              "靠外推" % (outside, 100.0 * outside / nblk))

    if a.average == "median":
        arr = np.stack(stored)
        psd_x = np.median(arr, axis=0)
        psd_std = None
        print("\n[平均] 跨 %d 块取**中位数**（抗地震离群段）" % nblk)
    else:
        psd_x = sum_psd / nblk
        psd_std = None
        print("\n[平均] 跨 %d 块取**均值**" % nblk)
    asd_x = np.sqrt(np.maximum(psd_x, 0.0))

    fit = fit_lorentzian(f, asd_x, a.nominal_f0, a.fit_half_width)
    print("\n[洛伦兹拟合] 位移谱在 %.3g Hz 附近的机械振子峰"
          % a.nominal_f0)
    if fit["ok"]:
        print("   中心频率 : f0 = %.6f Hz" % fit["f0_hz"])
        print("   线宽     : Δf = %.6f Hz (FWHM)" % fit["fwhm_hz"])
        print("   品质因数 : Q  = %.3f" % fit["q"])
        print("   拟合优度 : R² = %.5f（%d 点）"
              % (fit["r2"], fit["n_points"]))
        f0_fit, df_fit = fit["f0_hz"], fit["fwhm_hz"]
    else:
        print("   [警告] 拟合失败：%s；改用标称值 f0=%.4g, Δf=1%%*f0"
              % (fit["reason"], a.nominal_f0))
        f0_fit, df_fit = a.nominal_f0, 0.01 * a.nominal_f0

    with np.errstate(divide="ignore", invalid="ignore"):
        rnorm = np.sqrt((f0_fit ** 2 - f ** 2) ** 2
                        + (f * df_fit) ** 2) / f0_fit ** 2
    rnorm = np.where(np.isfinite(rnorm), rnorm, 0.0)
    asd_acc = asd_x * w0_2 * rnorm / 10.0
    i_lo = int(np.argmin(np.abs(f - 0.001)))
    i_f0 = int(np.argmin(np.abs(f - f0_fit)))
    print("   修正因子 : 1/|R| = %.4f (低频) .. %.4f (f0) .. "
          "%.4g (%.1f Hz)"
          % (rnorm[i_lo], rnorm[i_f0], rnorm[-1], f[-1]))
    print("              共振峰 %.4g -> %.4g µGal/√Hz（压低 %.2f 倍 = Q）"
          % (asd_x[i_f0] * w0_2 / 10.0,
             asd_acc[i_f0], rnorm[i_f0] ** -1 if rnorm[i_f0] else np.nan))

    if a.aux_filter > 0:
        import subprocess
        here_ = os.path.dirname(os.path.abspath(__file__))
        root_ = os.path.dirname(here_)

        dat = os.path.join(root_, "data", "data_100s.txt")
        try:
            import pipeline_config as _p2
            dat = os.path.join(_p2.DATA_DIR,
                               "data_%ds.txt" % _p2.PRIMARY_INTERVAL)
        except Exception:
            pass
        if not os.path.exists(dat):
            sys.exit("[错误] 找不到 %s，--aux-filter 需要原始 data_100s.txt"
                     % dat)
        fdat = os.path.join(os.path.dirname(dat),
                            os.path.basename(dat).replace(
                                ".txt", "_asd_filter.txt"))
        fout = os.path.join(a.out, "aux_filtered")
        os.makedirs(fout, exist_ok=True)
        print("=" * 72)
        print("[ASD 低频支路] 环境道低通 %.6g Hz（周期 %.2f h）"
              % (a.aux_filter, 1.0 / a.aux_filter / 3600.0))
        print("=" * 72)
        steps = [
            (["aux_filter.py", "--data", dat, "--out", fdat,
              "--cutoff", str(a.aux_filter)], "aux_filter.py：环境道低通"),
            (["calib.py", "--data", fdat, "--out", fout, "--aux-lp", "0"],
             "calib.py：在低通数据上重做 f(x)"),
            (["tide_correlation.py", "--data", fdat,
              "--curve", os.path.join(fout, "calib_curve_100s.csv"),
              "--out", fout, "--aux-lp", "0"],
             "tide_correlation.py：在低通数据上重做回归"),
        ]
        for args_, title in steps:
            argv_ = [sys.executable, os.path.join(here_, args_[0])] + args_[1:]
            print("\n>>> %s" % title)
            rc = subprocess.run(argv_).returncode
            if rc != 0:
                sys.exit("[错误] %s 返回码 %d" % (title, rc))
        fx3 = os.path.join(fout, "data_x3_corrected_100s.txt")
        if os.path.exists(fx3):
            a.x3 = fx3
            print("\n[ASD] 低频支路改用 %s" % fx3)
            print("      高频支路仍然从原始 laser 逐块算，不受影响\n")
        else:
            print("\n[警告] 没生成 %s，低频支路仍用原始回归输出" % fx3)

    asd_acc_raw = asd_x * w0_2 / 10.0
    fsA_nyq = np.nan
    f100 = s100 = None
    x3 = a.x3
    if x3 is None and not a.no_splice:
        cand = [os.path.join(a.out, "data_x3_corrected_100s.txt"),
                os.path.join(root, "pipeline_out",
                             "data_x3_corrected_100s.txt")]
        for c in cand:
            if os.path.exists(c):
                x3 = c
                break
    if x3 and os.path.exists(x3) and not a.no_splice:
        hdr, cols = None, {}
        col_keep = a.column_a
        tab = None
        with open(x3, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                if hdr is None:
                    hdr = line.rstrip("\n").split("\t")
                    if len(hdr) < 2:
                        hdr = line.split()
                    tab = "\t" if "\t" in line else None
                    continue
                parts = line.rstrip("\n").split("\t") if tab else line.split()
                for i, nm in enumerate(hdr):
                    if i < len(parts):
                        try:
                            cols.setdefault(nm, []).append(float(parts[i]))
                        except ValueError:
                            pass
        if col_keep in cols:
            if col_keep == "raw_x":
                conv100 = w0_2 / 10.0
            else:
                conv100 = UGAL_PER_NM_S2
            y100 = np.array(cols[col_keep]) * conv100
            fsA = 0.01
            f100, p100 = welch(y100, fs=fsA, nperseg=y100.size, noverlap=0,
                               detrend="linear", window="hann",
                               scaling="density")
            s100 = np.sqrt(np.maximum(p100, 0.0))
            fsA_nyq = fsA / 2.0
            print("\n[拼接] 100 s 支路 : %s  列 '%s'  %d 点  "
                  "Nyquist = %.5g Hz"
                  % (os.path.basename(x3), col_keep, y100.size, fsA_nyq))
            print("       注意：这条**始终用全部 %d 点**（整段回归结果），"
                  "不受 --hours 影响；" % y100.size)
            print("             --hours 只作用于逐块 I_raw 那条高频支路"
                  "（低频要长记录才有分辨率）")
        else:
            print("\n[拼接] [警告] %s 里没有列 '%s'，跳过拼接" % (x3, col_keep))

    f_splice = a.splice if a.splice > 0 else (
        fsA_nyq if np.isfinite(fsA_nyq) else 0.005)
    lo_ov = hi_ov = np.nan
    ratio_ob = np.nan
    if s100 is not None:
        m100 = (f100 > 0) & (f100 <= f_splice)
        mhi = (f > 0) & (f >= f_splice)
        if m100.sum() and (f > 0).sum():
            lo_ov = float(max(f100[m100].min(), f[f > 0].min()))
            hi_ov = float(f_splice)
        if hi_ov > lo_ov:
            A = asd_acc[None, :] if False else asd_acc
            mm = (f >= lo_ov) & (f <= hi_ov)
            nn = (f100 >= lo_ov) & (f100 <= hi_ov)
            if mm.sum() and nn.sum():
                ratio_ob = float(np.median(asd_acc[mm])
                                 / np.median(s100[nn]))
            print("       拼接频率 : %.6g Hz   重叠带 : %.4g .. %.4g Hz"
                  % (f_splice, lo_ov, hi_ov))
            if np.isfinite(ratio_ob):
                print("       重叠带高度比（20 Hz / 100 s）中位 = %.4f"
                      % ratio_ob)
                if a.match_overlap and ratio_ob > 0:
                    asd_acc = asd_acc / ratio_ob
                    asd_acc_raw = asd_acc_raw / ratio_ob
                    asd_x = asd_x / ratio_ob
                    print("       [--match-overlap] 已把高频支路整体除以 "
                          "%.4f" % ratio_ob)
                elif abs(ratio_ob - 1.0) > 0.15:
                    print("       （想让它连贯可加 --match-overlap）")

    fit_plot_scale = w0_2 / 10.0
    if a.match_overlap and np.isfinite(ratio_ob) and ratio_ob > 0:
        fit_plot_scale /= ratio_ob

    x_csv = os.path.join(a.out, "asd_new_x.csv")
    with open(x_csv, "w", encoding="utf-8") as fh:
        fh.write("# raw_x ASD from raw I_raw, per-block local slope\n")
        fh.write("# block=%.1f s  n_blocks=%d  average=%s  detrend=%s\n"
                 % (a.block, nblk, a.average, a.detrend))
        fh.write("# fs_in=%g Hz  fs_analysis=%g Hz  nperseg=%d  df=%.6g Hz\n"
                 % (a.rate, fs, npg, fs / npg))
        fh.write("# x_mean_nm %.6f .. %.6f\n"
                 % (x_means.min(), x_means.max()))
        fh.write("# f_hz,asd_x_nm_sqrtHz\n")
        for i in range(1, f.size):
            fh.write("%.8g,%.8g\n" % (f[i], asd_x[i]))

    if s100 is not None:
        c100 = os.path.join(a.out, "asd_new_100s.csv")
        with open(c100, "w", encoding="utf-8") as fh:
            fh.write("# 100 s branch (full record, not affected by --hours)"
                     "\n")
            fh.write("# column=%s  n_points=%d  nyquist=%.6g Hz\n"
                     % (a.column_a, s100.size * 0, fsA_nyq))
            fh.write("# f_hz,asd_uGal_sqrtHz\n")
            for i in range(1, f100.size):
                fh.write("%.8g,%.8g\n" % (f100[i], s100[i]))

    acc_csv = os.path.join(a.out, "asd_new_acc.csv")
    with open(acc_csv, "w", encoding="utf-8") as fh:
        fh.write("# acceleration ASD, transfer-corrected with "
                 "f0=%.6f dF=%.6f\n" % (f0_fit, df_fit))
        fh.write("# f_hz,asd_uGal_sqrtHz\n")
        for i in range(1, f.size):
            fh.write("%.8g,%.8g\n" % (f[i], asd_acc[i]))

    fit["block_sec"] = a.block
    fit["fs_in_hz"] = a.rate
    fit["fs_analysis_hz"] = fs
    fit["decimation"] = dec
    fit["nperseg"] = npg
    fit["n_blocks"] = nblk
    fit["n_blocks_skipped"] = n_skip
    fit["exclude_spans"] = [[float(x), float(y)] for x, y in excl]
    fit["average"] = a.average
    fit["detrend"] = a.detrend
    fit["x_mean_nm_min"] = float(x_means.min())
    fit["x_mean_nm_max"] = float(x_means.max())
    fit["k_min"] = float(ks.min())
    fit["k_max"] = float(ks.max())
    fit["k_spread"] = float(np.abs(ks).max() / np.abs(ks).min())
    fit["w0_2"] = w0_2
    fit["fit_on"] = "displacement ASD (nm/sqrt(Hz))"
    fit["plot_scale_to_uGal"] = float(fit_plot_scale)
    fit_json = os.path.join(a.out, "asd_new_fit.json")
    with open(fit_json, "w", encoding="utf-8") as fh:
        json.dump(fit, fh, indent=2, ensure_ascii=False)

    print("\n[输出]")
    extra = [os.path.join(a.out, "asd_new_100s.csv")] if s100 is not None \
        else []
    for p in (x_csv, acc_csv, fit_json) + tuple(extra):
        print("   %s" % p)

    if not a.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(10, 12))

        a0 = ax[0]
        if s100 is not None:
            m100 = (f100 > 0) & (f100 <= f_splice)
            a0.loglog(f100[m100], s100[m100], "-", lw=1.0, color="#d62728",
                      alpha=0.9,
                      label="100 s branch (column %s), cutoff %.4g Hz"
                            % (a.column_a, fsA_nyq))
            if hi_ov > lo_ov:
                a0.axvspan(lo_ov, hi_ov, color="#cccccc", alpha=0.55, lw=0,
                           label="overlap %.4g - %.4g Hz" % (lo_ov, hi_ov))
        mhi = f > 0
        lab = ("raw_x branch: per-block I_raw / |f'(x_mean)|, "
               "transfer divided out")
        if np.isfinite(ratio_ob):
            lab += "   [overlap level x%.2f]" % ratio_ob
        a0.loglog(f[mhi], asd_acc[mhi], "-", lw=1.0, color="#1f6fb4",
                  alpha=0.9, label=lab)
        if s100 is not None:
            a0.axvline(f_splice, color="gray", ls="--", lw=1.0)
            a0.annotate("splice %.4g Hz" % f_splice,
                        xy=(f_splice, a0.get_ylim()[1]), xycoords="data",
                        fontsize=8, color="gray", rotation=90,
                        ha="right", va="top")
        if s100 is not None:
            m_tide = (f100 >= 1.5e-5) & (f100 <= 4.5e-5)
            if m_tide.any():
                kk = np.argmax(s100[m_tide])
                xx, yy = f100[m_tide][kk], s100[m_tide][kk]
                a0.annotate("Tidal signal", xy=(xx, yy),
                            xytext=(xx * 0.30, yy * 0.45),
                            fontsize=9, color="#333333",
                            arrowprops=dict(arrowstyle="->", lw=0.9))
        m_ms = (f >= 0.05) & (f <= 0.5)
        if m_ms.any():
            kk = np.argmax(asd_acc[m_ms])
            xx, yy = f[m_ms][kk], asd_acc[m_ms][kk]
            a0.annotate("Microseism", xy=(xx, yy),
                        xytext=(xx * 1.6, yy * 0.35), fontsize=9,
                        color="#333333",
                        arrowprops=dict(arrowstyle="->", lw=0.9))
        a0.set_xlabel("Frequency / Hz")
        a0.set_ylabel("Acceleration ASD  uGal/$\\sqrt{Hz}$")
        a0.set_title("Gravimeter ASD: 100 s branch spliced with per-block "
                     "I_raw branch (gray = overlap)")
        a0.grid(True, which="both", alpha=0.3)
        a0.legend(fontsize=8, loc="lower left")

        a1 = ax[1]
        a1.loglog(f[mhi], asd_acc_raw[mhi], "-", lw=1.0, color="#d95f02",
                  alpha=0.9,
                  label="quasi-static a = x*w0^2 (not corrected)")
        a1.loglog(f[mhi], asd_acc[mhi], "-", lw=1.0, color="#1f6fb4",
                  alpha=0.9,
                  label="transfer divided out (f0=%.4f Hz, Q=%.2f)"
                        % (f0_fit, fit["q"] if fit["ok"] else float("nan")))
        mf = ((f >= fit["fit_window_hz"][0]) & (f <= fit["fit_window_hz"][1])
              & (f > 0))
        if fit["ok"]:
            a1.loglog(f[mf], lorentz_asd(f[mf], fit["A"], fit["f0_hz"],
                                         fit["fwhm_hz"], fit["C"])
                      * fit_plot_scale,
                      "--", lw=1.6, color="#7b3294",
                      label="Lorentzian fit (fitted on x, scaled to a)")
        a1.axvline(a.nominal_f0, color="gray", ls=":", lw=1.0,
                   label="nominal F0 = %.3g Hz" % a.nominal_f0)
        a1.set_xlabel("Frequency / Hz")
        a1.set_ylabel("Acceleration ASD  uGal/$\\sqrt{Hz}$")
        a1.set_title("Before / after transfer-function correction")
        a1.grid(True, which="both", alpha=0.3)
        a1.legend(fontsize=8, loc="lower left")

        fig.tight_layout()
        png = os.path.join(a.out, "fig_asd_new.png")
        fig.savefig(png, dpi=130)
        plt.close(fig)
        print("   %s" % png)

    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
