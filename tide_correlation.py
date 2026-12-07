#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataloader import (load_dataset, interval_tag, tagged,
                        fmt_epoch)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

try:
    import pipeline_config as _pc
    F0 = _pc.F0
    _DEFAULT_DATA = os.path.join(_pc.DATA_DIR,
                                 "data_%ds.txt" % _pc.PRIMARY_INTERVAL)
    _DEFAULT_OUT = _pc.OUT_DIR
    _DEFAULT_CURVE = os.path.join(_pc.OUT_DIR, "calib_curve.csv")
    _TIME_FORMAT = _pc.TIME_FORMAT
except Exception:
    F0 = 1.8
    _DEFAULT_DATA, _DEFAULT_OUT, _DEFAULT_CURVE = \
        "data.txt", "out", "curve.csv"
    _TIME_FORMAT = "%Y/%m/%d %H:%M:%S"

W0_2 = (2.0 * np.pi * F0) ** 2
UGAL_PER_NM = W0_2 / 10.0

RESID_MARK_LABEL = "最大残差点"


def setup_cjk():
    for nm in ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
               "WenQuanYi Micro Hei", "Microsoft YaHei", "SimSun",
               "SimHei"]:
        if nm in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [nm] + plt.rcParams["font.sans-serif"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True,
                         "grid.alpha": 0.3})


def term_meaning(nm):
    if nm.startswith("S "):
        return "实测位移 -> 潮汐加速度的比例（应 ~= w0^2）"
    if nm.startswith("k1"):
        return "漂移一次项（tau，线性）"
    if nm.startswith("k2"):
        return "漂移二次项（tau^2）"
    if nm.startswith("k3"):
        return "漂移三次项（tau^3）"
    if nm.startswith("ki"):
        return "参考激光 I_ref 的漂移/功率响应"
    if nm == "b" or nm.startswith("b "):
        return "常数项（整体偏置）"
    if nm.startswith("n_"):
        a = nm[2:]
        for pre, txt in (("temp", "温度"), ("pres", "气压"), ("mag", "磁场")):
            if a.startswith(pre):
                return "%s通道 %s 的响应系数" % (txt, a)
        return "环境道 %s 的响应系数" % a
    return ""


def read_curve(path):
    d = np.loadtxt(path, comments="#")
    if d.shape[1] >= 3:
        return d[:, 0], d[:, 2]
    return d[:, 0], d[:, 1]


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    resid = y - pred
    n, p = X.shape
    ss = float(resid @ resid)
    r2 = 1.0 - ss / float(((y - y.mean()) ** 2).sum())
    cov = (ss / max(n - p, 1)) * np.linalg.pinv(X.T @ X)
    return beta, pred, resid, np.sqrt(np.clip(np.diag(cov), 0, None)), r2


def allan_dev(y, m):
    n = len(y)
    if n < 2 * m:
        return np.nan
    d = y[m:] - y[:-m]
    cs = np.concatenate([[0.0], np.cumsum(d)])
    ssum = cs[m:] - cs[:-m]
    return float(np.sqrt(np.sum(ssum * ssum) / (2.0 * m * m * ssum.size)))


def fig_chain(t, series, out, dpi, dt=100.0, mark_h=None, tag=""):
    h = (t - t[0]) / 3600.0
    names = ["(a) raw_G（未去漂移）", "(b) raw_G（去漂移）",
             "(c) 回归输出 G", "(d) 残差（去潮汐）"]
    ms = np.unique(np.round(np.logspace(0, np.log10(len(t) // 4), 40)).astype(int))
    ms = ms[ms >= 1]
    tau = ms * dt
    adev = [np.array([allan_dev(y, int(m)) for m in ms]) for y in series]

    def lim(vals, pad=0.10):
        lo = min(float(np.nanmin(v)) for v in vals)
        hi = max(float(np.nanmax(v)) for v in vals)
        d = (hi - lo) if hi > lo else 1.0
        return lo - pad * d, hi + pad * d

    l_lo, l_hi = lim(series[1:])
    r_lo, r_hi = lim(adev[1:])

    fig, ax = plt.subplots(4, 2, figsize=(15, 15))
    for i, (nm, y) in enumerate(zip(names, series)):
        a = ax[i, 0]
        a.plot(h, y, lw=0.6, color="#1f77b4")
        if i == 0:
            lo, hi = float(y.min()), float(y.max())
            pad = 0.10 * (hi - lo) if hi > lo else 1.0
            a.set_ylim(lo - pad, hi + pad)
            if mark_h is not None and np.isfinite(mark_h):
                h_lo, h_hi = float(h.min()), float(h.max())
                h_span = (h_hi - h_lo) or 1.0
                right = (mark_h - h_lo) < 0.5 * h_span
                tx = mark_h + (0.32 * h_span if right else -0.32 * h_span)
                tx = min(max(tx, h_lo + 0.02 * h_span), h_hi - 0.02 * h_span)
                ty = lo + 0.78 * (hi - lo) if hi > lo else hi
                a.annotate(RESID_MARK_LABEL, xy=(mark_h, hi * 0.82 if hi else 0.0),
                           xytext=(tx, ty), fontsize=10, color="red",
                           ha="center",
                           arrowprops=dict(arrowstyle="->", color="red", lw=1.2))
        else:
            a.set_ylim(l_lo, l_hi)
        a.set_ylabel("Acceleration (µGal)")
        a.set_title("%s    σ = %.2f µGal" % (nm, y.std()), fontsize=10)
        if i == 3:
            a.set_xlabel("相对时间 / h")

        a = ax[i, 1]
        sd = adev[i]
        a.loglog(tau, sd, "o-", ms=3, lw=1.2, color="#1f77b4")
        if i == 0:
            a.set_ylim(*lim([sd]))
        else:
            a.set_ylim(r_lo, r_hi)
        a.set_xlabel("Averaging time (s)")
        a.set_ylabel("Allan deviation (µGal)")
        a.grid(True, which="both", alpha=0.3)
        a.set_title("(%s) Allan   τ=%.0f s: %.2f µGal   min: %.2f µGal"
                    % ("efgh"[i], tau[0], sd[0], np.nanmin(sd)), fontsize=10)
    fig.tight_layout()
    p = tagged(out, "fig_allan", tag, "png")
    fig.savefig(p, dpi=dpi); plt.close(fig)
    return p, tau, adev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=_DEFAULT_DATA)
    ap.add_argument("--curve", default=_DEFAULT_CURVE)
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--no-iref", action="store_true")
    ap.add_argument("--aux-lp", type=float, default=None,
                    help="环境道低通截止(Hz)，覆盖 pipeline_config."
                         "REG_AUX_LOWPASS_HZ；0 = 不滤")
    ap.add_argument("--drop", type=int, nargs="*", default=[],
                    help="剔除的列号(1-based)，如 --drop 9")
    ap.add_argument("--allan", action="store_true",
                    help="额外出 Allan 方差图与 allan_*.csv")
    ap.add_argument("--allan-dir", default=None,
                    help="Allan 相关输出放哪个目录；默认跟 --out 一样")
    ap.add_argument("--only-allan", action="store_true",
                    help="只写 Allan 相关输出（fig_allan/allan/figdata_allan），"
                         "跳过 regress_model / data_x3_corrected / "
                         "tide_series_ugal / fig_* / 贡献表。"
                         "给 [4] allan 用，避免重写主线结果")
    ap.add_argument("--tag", default=None,
                    help="输出文件名后缀，默认从数据文件名推导（data_10s.txt -> 10s）")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    setup_cjk()

    a.allan_dir = a.allan_dir or a.out
    if a.only_allan and not a.allan:
        sys.exit("[错误] --only-allan 要和 --allan 一起用")
    if a.only_allan:
        print("[模式] --only-allan：只写 Allan 相关输出，主线文件不动")
    tag = a.tag if a.tag is not None else interval_tag(a.data)
    if tag:
        print("[间隔] %s（输出文件名都会带这个后缀）" % tag)

    ds = load_dataset(a.data)
    if not ds["tide_ok"]:
        sys.exit("[错误] %s 的 tide 列还是空的（nan）。\n"
                 "  先把它填好再跑回归：\n"
                 "    * 手工填：编辑 %s 的第 3 列\n"
                 "    * 自动填：python fill_tide.py --tide <潮汐文件> --data %s"
                 % (a.data, a.data, a.data))
    t = ds["t"]
    tide = ds["tide"]
    isig, iref = ds["isig"], ds["iref"]
    aux = ds["aux"]
    names_aux = list(ds["aux_names"])
    _lp = a.aux_lp
    if _lp is None:
        _lp = float(getattr(_pc, "REG_AUX_LOWPASS_HZ", 0.0) or 0.0)
    if aux.size and _lp > 0:
        from calib import aux_lowpass
        _fs = 1.0 / float(np.median(np.diff(ds["t"])))
        print("环境道低通 : 截止 %.4g Hz（周期 %.2f h），%d 条通道"
              % (_lp, 1.0 / _lp / 3600.0, aux.shape[1]))
        aux = aux_lowpass(aux, _fs, _lp)
    elif aux.size:
        print("环境道低通 : 关闭（生效值 0；来源 %s）"
              % ("命令行 --aux-lp" if a.aux_lp is not None else
                 "pipeline_config.REG_AUX_LOWPASS_HZ"))

    kee = [j for j in range(aux.shape[1]) if (j + 5) not in a.drop]
    aux, names_aux = aux[:, kee], [names_aux[j] for j in kee]

    bad = ~(np.isfinite(t) & np.isfinite(tide) & np.isfinite(isig)
            & np.isfinite(iref))
    if aux.size:
        bad |= ~np.isfinite(aux).all(axis=1)
    if bad.any():
        print("[预处理] 丢掉 %d 行含 nan 的数据，剩 %d 行"
              % (int(bad.sum()), int((~bad).sum())))
        t, tide, isig, iref = t[~bad], tide[~bad], isig[~bad], iref[~bad]
        aux = aux[~bad]

    t_abs = fmt_epoch(t, _TIME_FORMAT)
    raw_i = isig / iref

    xt, it = read_curve(a.curve)
    o = np.argsort(it)
    raw_x = np.interp(raw_i, it[o], xt[o])
    x_ug = raw_x * UGAL_PER_NM
    th_ug = tide / 10.0
    outside = float(((raw_i < it.min()) | (raw_i > it.max())).mean())

    tmid = 0.5 * (t[0] + t[-1]); thalf = 0.5 * (t[-1] - t[0])
    tau = (t - tmid) / thalf
    n = t.size

    base = [raw_x, tau, np.ones(n)]
    bnames = ["S (raw_x)", "k1 (tau)", "b"]
    if not a.no_iref:
        base.append(iref - iref.mean()); bnames.append("ki (I_ref)")
    ma = aux.mean(axis=0)
    for j in range(aux.shape[1]):
        base.append(aux[:, j] - ma[j]); bnames.append("n_%s" % names_aux[j])
    Xb = np.column_stack(base); nb = Xb.shape[1]
    X = Xb; names = list(bnames)
    if a.order >= 2:
        X = np.column_stack([X, tau ** 2]); names.append("k2 (tau^2)")
    if a.order >= 3:
        X = np.column_stack([X, tau ** 3]); names.append("k3 (tau^3)")

    print("=" * 72)
    print("潮汐回归（反向，全部回归量都贡献）")
    print("=" * 72)
    print("  数据     : %s  %d 点  跨度 %.3f 天" % (a.data, n, (t[-1]-t[0])/86400))
    print("  f(x) 曲线: %s   x∈[%.1f, %.1f] nm   %.1f%% 点落在标定范围外"
          % (a.curve, xt.min(), xt.max(), 100 * outside))
    print("  raw_x    : %.2f .. %.2f nm = %.1f .. %.1f µGal   std %.2f µGal"
          % (raw_x.min(), raw_x.max(), x_ug.min(), x_ug.max(), x_ug.std()))
    print("  F0       : %.4g Hz   w0^2 = %.4f s^-2   1 nm = %.4f µGal"
          % (F0, W0_2, UGAL_PER_NM))
    print("  自变量   : S·raw_x, tau, 1, %s%s"
          % ("I_ref, " if not a.no_iref else "", ", ".join(names_aux)))
    print("")
    print("  分阶拟合：")
    for od in range(1, a.order + 1):
        nc = nb + (od - 1)
        b_, p_, r_, se_, r2_ = ols(X[:, :nc], tide)
        print("    order %d : R2 = %.6f   RMS = %7.3f µGal"
              % (od, r2_, np.sqrt((r_ ** 2).mean()) / 10.0))

    beta, pred, resid, se, r2 = ols(X, tide)
    R = float(np.corrcoef(pred, tide)[0, 1])
    rms = float(np.sqrt((resid ** 2).mean()))
    S = float(beta[0])
    print("")
    print("  最终模型（order %d, npar %d, ndata %d）：" % (a.order, X.shape[1], n))
    for nm, c, e in zip(names, beta, se):
        print("    %-14s = %+.8e  ± %.2e" % (nm, c, e))
    print("")

    print("  各回归量的贡献（单位 µGal；contribution = |系数| x 该列的 std）：")
    print("    %-13s %10s %11s %8s %11s %8s  %s"
          % ("回归量", "该列 std", "系数", "t 值", "贡献 std", "占总值", "含义"))
    _tot = tide.std() * 1.0
    contrib = []
    for j, (nm, c, e) in enumerate(zip(names, beta, se)):
        cs = float(X[:, j].std())
        cn = abs(float(c)) * cs / 10.0
        tv = float(c) / float(e) if e else float("nan")
        contrib.append((nm, cs, float(c), tv, cn,
                        100.0 * cn / (_tot / 10.0) if _tot else float("nan")))
    for nm, cs, c, tv, cn, pct in sorted(contrib, key=lambda r: -r[4]):
        mg = term_meaning(nm)
        if cs == 0:
            print("    %-13s %10s %11.4g %8.2f %11s %8s  %s"
                  % (nm, "常数", c, tv, "-", "-", mg))
            continue
        print("    %-13s %10.4g %11.4g %8.2f %11.4g %7.1f%%  %s"
              % (nm, cs, c, tv, cn, pct, mg))
    _sum2 = float(np.sqrt(sum(r[4] ** 2 for r in contrib if r[1] > 0)))
    print("    %-13s %10s %11s %8s %11.4g %8s  %s"
          % ("(平方和)", "", "", "", _sum2, "", "各项贡献的平方和"))
    print("    tide 自身 std = %.4g µGal，拟合值 pred 的 std = %.4g µGal"
          % (_tot / 10.0, pred.std() / 10.0))
    print("    贡献只反映'这一项给拟合值带来多大起伏'；要看是否显著看 t 值，")
    print("    |t| < 2 的基本就是在拟合噪声（可以 --drop 掉）。")

    sum_path = tagged(a.out, "calib_summary", tag, "txt")
    MARK = "\n" + "=" * 72 + "\n== 潮汐回归：各回归量的贡献（tide_correlation.py 追加）" \
           "\n" + "=" * 72 + "\n"
    try:
        head_txt = ""
        if os.path.exists(sum_path):
            head_txt = open(sum_path, "r", encoding="utf-8",
                            errors="replace").read()
            j = head_txt.find(MARK)
            if j >= 0:
                head_txt = head_txt[:j]
        lines = []
        lines.append("数据文件 : %s" % os.path.basename(a.data))
        lines.append("f(x)曲线 : %s" % os.path.basename(a.curve))
        lines.append("点数     : %d   跨度 %.3f 天" % (n, (t[-1]-t[0])/86400))
        lines.append("模型     : tide ~ S*raw_x + k1*tau + k2*tau^2 + "
                     "k3*tau^3 + b")
        lines.append("           + ki*(I_ref-meani) + sum n_j*(aux_j-mean_j)")
        lines.append("R2 = %.6f     corr(pred,tide) = %.6f" % (r2, R))
        lines.append("RMS = %.3f nm/s^2 = %.3f uGal" % (rms, rms / 10.0))
        lines.append("")
        lines.append("贡献 = |系数| x 该列自身的 std，也就是这一项给拟合值带来"
                     "多大起伏。")
        lines.append("各项之间相关，占比加起来会超过 100%，看相对大小即可。")
        lines.append("|t| < 2 的基本是在拟合噪声，可以用 --drop 去掉。")
        lines.append("")
        lines.append("%-13s %10s %11s %8s %11s %8s  %s"
                     % ("回归量", "该列std", "系数", "t值", "贡献std",
                        "占总值", "含义"))
        lines.append("-" * 110)
        for nm, cs, c, tv, cn, pct in sorted(contrib, key=lambda r: -r[4]):
            mg = term_meaning(nm)
            if cs == 0:
                lines.append("%-13s %10s %11.4g %8.2f %11s %8s  %s"
                             % (nm, "常数", c, tv, "-", "-", mg))
            else:
                lines.append("%-13s %10.4g %11.4g %8.2f %11.4g %7.1f%%  %s"
                             % (nm, cs, c, tv, cn, pct, mg))
        lines.append("%-13s %10s %11s %8s %11.4g %8s  %s"
                     % ("(平方和)", "", "", "", _sum2, "", "各项贡献的平方和"))
        lines.append("")
        lines.append("tide 自身 std = %.4g uGal    拟合值 pred std = %.4g uGal"
                     % (_tot / 10.0, pred.std() / 10.0))
        if not a.only_allan:
            with open(sum_path, "w", encoding="utf-8") as fh:
                fh.write(head_txt.rstrip("\n") + "\n" + MARK
                         + "\n".join(lines) + "\n")
            print("    贡献表已追加到 %s" % os.path.basename(sum_path))
    except OSError as _e:
        print("    [警告] 写不进 %s：%s" % (sum_path, _e))
    print("")
    print("  S       = %.4f      S/w0^2 = %.4f" % (S, S / W0_2))
    print("  corr(pred, tide) = %.6f" % R)
    print("  R2               = %.6f" % r2)
    print("  RMS              = %.3f nm/s² = %.3f µGal" % (rms, rms / 10.0))
    if abs(S) > 1e-9:
        pd_ = 86400.0 / thalf
        print("  漂移(位移域) a1 = %+.4e nm/day  a2 = %+.4e  a3 = %+.4e"
              % (beta[1] / S * pd_, beta[nb] / S * pd_ ** 2 if a.order >= 2 else 0,
                 beta[nb + 1] / S * pd_ ** 3 if a.order >= 3 else 0))
    print("=" * 72)

    model = dict(
        version=1,
        description="tide ~ S*raw_x + k1*tau + k2*tau^2 + k3*tau^3 + b "
                    "+ ki*(I_ref-iref_mean) + sum n_j*(aux_j-aux_mean_j)",
        f0=F0, w0_2=W0_2, ugal_per_nm=UGAL_PER_NM,
        data_file=os.path.abspath(a.data),
        curve_file=os.path.abspath(a.curve),
        order=int(a.order), use_iref=bool(not a.no_iref),
        n_points=int(n), t_first=float(t[0]), t_last=float(t[-1]),
        tmid=float(tmid), thalf=float(thalf),
        S=S, R=R, R2=float(r2), RMS_ns2=rms, RMS_ugal=rms / 10.0,
        iref_mean=float(iref.mean()),
        aux_names=list(names_aux),
        aux_mean=[float(v) for v in ma],
        names=[str(x) for x in names],
        beta=[float(v) for v in beta],
        std_err=[float(v) for v in se],
    )
    if not a.only_allan:
        model_path = tagged(a.out, "regress_model", tag, "json")
        with open(model_path, "w", encoding="utf-8") as f:
            json.dump(model, f, indent=2, ensure_ascii=False)
        print("已写出 %s（该间隔的完整回归模型）" % model_path)

    Dterm = beta[1] * tau + beta[2]
    if a.order >= 2:
        Dterm = Dterm + beta[nb] * tau ** 2
    if a.order >= 3:
        Dterm = Dterm + beta[nb + 1] * tau ** 3
    x_drift = -Dterm / S

    corrected_ns2 = pred
    residual_ns2 = pred - tide
    contamination_ns2 = S * raw_x - pred
    if not a.only_allan:
        x3_path = tagged(a.out, "data_x3_corrected", tag, "txt")
        with open(x3_path, "w", encoding="utf-8") as f:
            f.write("# tab separated, 7 columns\n")
            f.write("# t_s        : time in seconds (%s)\n"
                    % ("epoch seconds" if ds["absolute"] else "seconds from start"))
            f.write("# t_abs      : local absolute time (same instant as t_s)\n")
            f.write("# raw_x      : nm;  target/corrected/residual/contamination:"
                    " nm/s^2  (F0=%.4g)\n" % F0)
            f.write("# free S = %.6g\n# fit order = %d\n" % (S, a.order))
            f.write("t_s\tt_abs\traw_x\ttarget\tcorrected\tresidual\t"
                    "contamination\n")
            rows = []
            for i in range(n):
                rows.append("%.8g\t%s\t%.8g\t%.8g\t%.8g\t%.8g\t%.8g"
                            % (t[i], t_abs[i], raw_x[i], tide[i],
                               corrected_ns2[i], residual_ns2[i],
                               contamination_ns2[i]))
            f.write("\n".join(rows) + "\n")
        series_path = tagged(a.out, "tide_series_ugal", tag, "csv")
        with open(series_path, "w", encoding="utf-8") as f:
            f.write("t_s,t_abs,t_hour,raw_x_nm,raw_G_nodrift_uGal,"
                    "raw_G_dedrift_uGal,G_regress_uGal,tide_uGal,residual_uGal\n")
            Sx_ug = S * raw_x / 10.0
            rg_ug = (S * raw_x + Dterm) / 10.0
            rows = []
            for i in range(n):
                rows.append("%.6f,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f"
                            % (t[i], t_abs[i], (t[i] - t[0]) / 3600.0, raw_x[i],
                               Sx_ug[i], rg_ug[i], corrected_ns2[i] / 10.0,
                               tide[i] / 10.0, residual_ns2[i] / 10.0))
            f.write("\n".join(rows) + "\n")
        print("已写出 %s（与你的脚本同格式）" % x3_path)
        print("已写出 %s（µGal 版，含全部时域序列）" % series_path)

    raw_G_ns2 = S * raw_x + Dterm
    raw_G = raw_G_ns2 / 10.0

    if not a.only_allan:
        fig_te = tagged(a.out, "figdata_theory_vs_experiment", tag, "csv")
        with open(fig_te, "w", newline="", encoding="utf-8") as f:
            f.write("# All data behind fig_theory_vs_experiment"
                    " (one row per point)\n")
            f.write("# t_abs is local absolute time, t_s/t_hour are relative\n")
            f.write("# panel_a: raw_x_nm (left axis), x_drift_nm (left axis),"
                    " raw_G_uGal (right axis)\n")
            f.write("# panel_b: tide_uGal, pred_uGal\n")
            f.write("# panel_c: residual_uGal\n")
            w = csv.writer(f)
            w.writerow(["t_s", "t_abs", "t_hour", "raw_x_nm", "x_drift_nm",
                        "raw_G_uGal", "tide_uGal", "pred_uGal", "residual_uGal"])
            for i in range(n):
                w.writerow(["%.1f" % t[i], t_abs[i],
                            "%.6f" % ((t[i] - t[0]) / 3600.0),
                            "%.8g" % raw_x[i], "%.8g" % x_drift[i],
                            "%.8g" % raw_G[i], "%.8g" % (tide[i] / 10.0),
                            "%.8g" % (corrected_ns2[i] / 10.0),
                            "%.8g" % (residual_ns2[i] / 10.0)])
        print("已写出 %s（潮汐对比图的逐点数据，含漂移曲线）" % fig_te)

    corrected = corrected_ns2 / 10.0
    tgt = tide / 10.0
    h = (t - t[0]) / 3600.0

    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(3, 1, hspace=0.42)

    ax = fig.add_subplot(gs[0])
    l1, = ax.plot(h, raw_x, lw=0.7, color="#888888", label="raw_x")
    l2, = ax.plot(h, x_drift, lw=1.5, ls="--", color="#2ca02c", label="漂移")
    ax.set_ylabel("位移 / nm")
    ax2 = ax.twinx()
    l3, = ax2.plot(h, raw_G, lw=1.0, color="#1f6fb4",
                   label="raw_G = S·(raw_x − 漂移)")
    ax2.set_ylabel("raw_G / µGal", color="#1f6fb4")
    ax2.grid(False)
    ax.set_title("(a) raw_x 与漂移（左轴 nm）；扣漂移后直接按系数算的加速度 raw_G"
                 "（右轴 µGal，未对变量回归）")
    ax.legend(handles=[l1, l2, l3], loc="upper left", fontsize=9)

    ax = fig.add_subplot(gs[1])
    ax.plot(h, tgt, lw=1.4, color="k", label="理论潮汐 ETGTAB")
    ax.plot(h, corrected, lw=0.8, color="#d95f02",
            label="回归 pred   R = %.6f" % R)
    ax.set_ylabel("重力 / µGal")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("(b) 回归复现的潮汐   R = %.6f   R² = %.6f   RMS = %.3f µGal"
                 % (R, r2, rms / 10))

    ax = fig.add_subplot(gs[2])
    ax.plot(h, corrected - tgt, lw=0.7, color="#7b3294")
    ax.axhline(0, color="k", lw=0.5)
    for s_, ls in [(1, "--"), (2, ":")]:
        ax.axhline(s_ * rms / 10, color="gray", lw=0.6, ls=ls)
        ax.axhline(-s_ * rms / 10, color="gray", lw=0.6, ls=ls)
    ax.set_ylabel("残差 / µGal")
    ax.set_xlabel("时间 / 小时")
    ax.set_title("(c) 残差   RMS = %.3f µGal" % (rms / 10))

    fig.suptitle("潮汐回归：raw_x / 漂移 / raw_G / 理论 / 残差   （F0 = %.3g Hz，"
                 "S = %.4f，S/w0² = %.4f）" % (F0, S, S / W0_2),
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    if not a.only_allan:
        p = tagged(a.out, "fig_theory_vs_experiment", tag, "png")
        fig.savefig(p, dpi=140); plt.close(fig)
        print("[图] %s" % p)
    print("  raw_x   %.1f .. %.1f nm" % (raw_x.min(), raw_x.max()))
    print("  漂移    %.1f .. %.1f nm" % (x_drift.min(), x_drift.max()))
    print("  raw_G   %.1f .. %.1f µGal" % (raw_G.min(), raw_G.max()))

    Sx = S * raw_x / 10.0
    rawG2 = raw_G
    Gfit = corrected_ns2 / 10.0
    resid_ug = (corrected_ns2 - tide) / 10.0
    labels = ["(a) raw_G（未去漂移）", "(b) raw_G（去漂移）",
              "(c) 回归输出 G", "(d) 残差（去潮汐）"]
    series4 = [Sx, rawG2, Gfit, resid_ug]
    dt = float(np.median(np.diff(t)))

    os.makedirs(a.allan_dir, exist_ok=True)
    figdata = tagged(a.allan_dir, "figdata_allan", tag, "csv")
    with open(figdata, "w", newline="", encoding="utf-8") as f:
        f.write("# Time-domain data of the four signal chains (uGal).\n")
        f.write("# This is exactly the LEFT column of fig_allan_%s.png\n"
                % (tag or "tag"))
        f.write("# The RIGHT column (Allan curves) is in allan_%s.csv\n"
                % (tag or "tag"))
        f.write("# t_abs is local absolute time, t_s/t_hour are relative\n")
        w = csv.writer(f)
        w.writerow(["t_s", "t_abs", "t_hour", "raw_G_nodrift_uGal",
                    "raw_G_dedrift_uGal", "G_regress_uGal", "residual_uGal"])
        for i in range(t.size):
            w.writerow(["%.1f" % t[i], t_abs[i],
                        "%.6f" % ((t[i] - t[0]) / 3600.0),
                        "%.8g" % Sx[i], "%.8g" % rawG2[i],
                        "%.8g" % Gfit[i], "%.8g" % resid_ug[i]])
    print("已写出 %s（Allan 图左列的时域数据）" % figdata)

    if a.allan:
        ie = int(np.argmax(np.abs(resid_ug)))
        p2, tau, adev = fig_chain(t, series4, a.allan_dir, 140, dt=dt,
                                  mark_h=(t[ie] - t[0]) / 3600.0, tag=tag)
        print("[图] %s" % p2)
        allan_csv = tagged(a.allan_dir, "allan", tag, "csv")
        with open(allan_csv, "w", newline="", encoding="utf-8") as f:
            f.write("# Overlapping Allan deviation, tau = m*dt, "
                    "dt = %.3f s\n" % dt)
            w = csv.writer(f)
            w.writerow(["tau_s", "adev_a_nodrift_uGal", "adev_b_dedrift_uGal",
                        "adev_c_regress_uGal", "adev_d_residual_uGal"])
            for k in range(len(tau)):
                w.writerow(["%.6g" % tau[k]] + [
                    "" if not np.isfinite(v[k]) else "%.8g" % v[k]
                    for v in adev])
        print("已写出 %s（Allan 曲线数据）" % allan_csv)
    else:
        print("[跳过] 未加 --allan，不生成 Allan 图与 allan_*.csv")

    for nm, y in zip(labels, series4):
        print("  %-22s σ = %7.2f µGal" % (nm, y.std()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
