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

try:
    from scipy.optimize import least_squares
except ImportError:
    sys.exit("需要 scipy：apt install python3-scipy 或 pip install scipy")

def aux_lowpass(aux, fs, cutoff_hz, order=4):
    cut = float(cutoff_hz or 0.0)
    if aux is None or aux.size == 0 or cut <= 0:
        return aux
    nyq = 0.5 * float(fs)
    if cut >= nyq:
        return aux
    try:
        from scipy.signal import butter, filtfilt
    except ImportError:
        return aux
    b, a = butter(order, cut / nyq, "low")
    out = np.array(aux, dtype=float, copy=True)
    padlen = 3 * max(len(a), len(b))
    if out.shape[0] <= padlen:
        return out
    for j in range(out.shape[1]):
        out[:, j] = filtfilt(b, a, out[:, j])
    return out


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
    _DEFAULT_DATA = os.path.join(_pc.DATA_DIR,
                                 "data_%ds.txt" % _pc.PRIMARY_INTERVAL)
    _DEFAULT_OUT = _pc.OUT_DIR
    _DEFAULT_F0 = _pc.F0
    _DEFAULT_TIME_FMT = _pc.TIME_FORMAT
    _DEFAULT_AUX_LP = float(getattr(_pc, "REG_AUX_LOWPASS_HZ", 0.0) or 0.0)
except Exception:
    _DEFAULT_DATA, _DEFAULT_OUT, _DEFAULT_F0 = "data.txt", "out", 1.8
    _DEFAULT_TIME_FMT = "%Y/%m/%d %H:%M:%S"
    _DEFAULT_AUX_LP = 0.0

try:
    from matplotlib import font_manager

    def _cjk():
        prefer = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
                  "WenQuanYi Micro Hei", "Source Han Sans SC",
                  "Microsoft YaHei", "SimSun", "SimHei"]
        have = {f.name for f in font_manager.fontManager.ttflist}
        for nm in prefer:
            if nm in have:
                plt.rcParams["font.sans-serif"] = [nm] + \
                    plt.rcParams["font.sans-serif"]
                break
        plt.rcParams["axes.unicode_minus"] = False
except Exception:
    def _cjk():
        pass


CONFIG = dict(
    data_file=_DEFAULT_DATA,
    out_dir=_DEFAULT_OUT,
    f0=_DEFAULT_F0,
    poly=3,
    drift_order=3,
    t0=0.0,
    t1=None,
    aux_cols=None,
    fit_x0=False,
    fix_slope=None,
    slope_at=None,
    dedup_aux=True,
    aux_lowpass_hz=_DEFAULT_AUX_LP,
    ridge_alpha=0.0,
    multistart=True,
    loss="linear",
    tf_scale=1.0,
    time_format=_DEFAULT_TIME_FMT,
)


def load_data(path, cfg):
    if not os.path.exists(path):
        sys.exit(f"[错误] 找不到 {path}")
    ds = load_dataset(path)

    if not ds["tide_ok"]:
        sys.exit(
            "[错误] %s 的 tide 列还是空的（nan）。\n"
            "  理论潮汐是外部数据（ETGTAB），需要先填进第 3 列：\n"
            "    * 手工填：直接编辑 %s 的第 3 列\n"
            "    * 自动填：python fill_tide.py --tide <潮汐文件> --data %s\n"
            % (path, path, path))

    ncol = 4 + ds["aux"].shape[1]
    if ncol < 4:
        sys.exit(f"[错误] {path} 至少需要 4 列，现在只有 {ncol} 列")

    if cfg["aux_cols"] is None:
        idx = list(range(ds["aux"].shape[1]))
    else:
        idx = [j for j in range(ds["aux"].shape[1])
               if (5 + j) in cfg["aux_cols"]]

    t = ds["t"]
    isig = ds["isig"]
    tide = ds["tide"]
    iref = ds["iref"]
    aux = ds["aux"][:, idx] if idx else np.empty((ds["n"], 0))
    aux_names = [ds["aux_names"][j] for j in idx]
    _lp = float(cfg.get("aux_lowpass_hz") or 0.0)
    if aux.size and _lp > 0:
        _fs = 1.0 / float(np.median(np.diff(t))) if t.size > 1 else 0.0
        if _fs > 0:
            aux = aux_lowpass(aux, _fs, _lp)
            print("[环境道低通] 截止 %.4g Hz（周期 %.2f h），%d 条通道"
                  % (_lp, 1.0 / _lp / 3600.0, aux.shape[1]))
    elif aux.size:
        print("[环境道低通] 关闭（生效值 0；来源 %s）"
              % ("命令行 --aux-lp"
                 if cfg.get("_aux_lp_cli") else
                 "pipeline_config.REG_AUX_LOWPASS_HZ"))


    bad = ~(np.isfinite(t) & np.isfinite(isig) & np.isfinite(tide)
            & np.isfinite(iref))
    if aux.size:
        bad |= ~np.isfinite(aux).all(axis=1)
    if bad.any():
        print(f"[预处理] 丢掉 {int(bad.sum())} 行含 nan 的数据"
              f"（辅助道边缘缺失），剩 {int((~bad).sum())} 行")
        t, isig, tide, iref = t[~bad], isig[~bad], tide[~bad], iref[~bad]
        aux = aux[~bad]

    return dict(t=t, isig=isig, tide=tide, iref=iref, aux=aux,
                aux_names=aux_names)


def dedup(aux, names):
    keep, dropped = [], []
    for j in range(aux.shape[1]):
        dup = None
        for k in keep:
            if np.allclose(aux[:, j], aux[:, k], rtol=1e-12):
                dup = k
                break
        if dup is None:
            keep.append(j)
        else:
            dropped.append((names[j], names[dup]))
    for a, b in dropped:
        print(f"[预处理] 辅助道 {a} 与 {b} 完全相同 -> 剔除 {a}")
    return aux[:, keep], [names[j] for j in keep]


class Model:

    def __init__(self, t, ratio, tide, aux, f0, poly, nd, fit_x0,
                 ridge_alpha=0.0, fix_slope=None, slope_at=None):
        self.t = t
        self.ratio = ratio
        self.n = len(t)
        self.deg = int(poly)
        self.nd = int(nd)
        self.fit_x0 = bool(fit_x0)
        self.ridge_alpha = float(ridge_alpha)
        self.fix_slope = fix_slope
        self.slope_at = slope_at
        self.w0_2 = (2.0 * np.pi * f0) ** 2
        self.tide_x = tide / self.w0_2

        t0 = t[0]
        tv = (t - t0) / 86400.0
        self.tv = tv
        self.tv_mean = float(tv.mean())
        self.half = max(float(tv.max() - tv.min()) / 2.0, 1e-9)
        self.u = (tv - self.tv_mean) / self.half

        self.aux_m = aux.mean(axis=0) if aux.size else np.zeros(0)
        self.aux_s = aux.std(axis=0) if aux.size else np.zeros(0)
        self.aux_s[self.aux_s < 1e-12] = 1.0
        self.aux_n = (aux - self.aux_m) / self.aux_s if aux.size else aux
        self.naux = self.aux_n.shape[1]

        self.uB = np.column_stack([self.u ** k for k in range(1, self.nd + 1)])
        self.Jx_static = np.column_stack(
            [self.uB, self.aux_n] +
            ([np.ones(self.n)] if self.fit_x0 else []))

    @property
    def nfree(self):
        return self.nd + self.naux + (1 if self.fit_x0 else 0)

    def x_of(self, p):
        return self.Jx_static @ p + self.tide_x

    def fmat(self, x):
        return np.column_stack([x ** k for k in range(self.deg + 1)])

    def fit_a(self, x):
        F = self.fmat(x)
        if self.fix_slope is not None:
            xr = self.slope_at if self.slope_at is not None else float(np.median(x))
            c = np.array([0.0] + [k * xr ** (k - 1)
                                  for k in range(1, self.deg + 1)])
            return constrained_lsq(F, self.ratio, c, float(self.fix_slope)), F
        if self.ridge_alpha > 0:
            nrm = np.linalg.norm(F, axis=0)
            nrm[nrm == 0] = 1.0
            Fn = F / nrm
            G = Fn.T @ Fn + self.ridge_alpha * np.eye(Fn.shape[1])
            a = np.linalg.solve(G, Fn.T @ self.ratio) / nrm
        else:
            a, *_ = np.linalg.lstsq(F, self.ratio, rcond=None)
        return a, F

    def resid(self, p):
        x = self.x_of(p)
        a, F = self.fit_a(x)
        return F @ a - self.ratio

    def full_resid(self, q):
        p, a = q[:self.nfree], q[self.nfree:]
        F = self.fmat(self.x_of(p))
        return F @ a - self.ratio


def constrained_lsq(F, y, c, s):
    a_p, *_ = np.linalg.lstsq(F, y, rcond=None)
    _, _, vt = np.linalg.svd(c.reshape(1, -1))
    N = vt[1:].T
    k = (s - float(c @ a_p)) / float(c @ c)
    a0 = a_p + c * k
    z, *_ = np.linalg.lstsq(F @ N, y - F @ a0, rcond=None)
    return a0 + N @ z


def numerical_jac(fun, q, rel=1e-6):
    J = np.empty((len(fun(q)), len(q)))
    for i in range(len(q)):
        h = rel * max(abs(q[i]), 1.0)
        qp = q.copy(); qp[i] += h
        qm = q.copy(); qm[i] -= h
        J[:, i] = (fun(qp) - fun(qm)) / (2.0 * h)
    return J


def initial_guesses(M, cfg):
    p0 = np.zeros(M.nfree)
    guesses = [p0.copy()]
    try:
        co = np.polyfit(M.tv, M.ratio, M.nd)[::-1]
        base = co[1:]
        xr = M.tide_x
        F = M.fmat(xr)
        a, *_ = np.linalg.lstsq(F, M.ratio, rcond=None)
        dfdx = np.column_stack([k * a[k] * xr ** (k - 1)
                                for k in range(1, M.deg + 1)]).sum(axis=1)
        slope = float(np.median(np.abs(dfdx))) or 1e-6
        for fac in (1.0, 0.3, 3.0):
            g = np.zeros(M.nfree)
            g[:M.nd] = base[:M.nd] / slope * fac * 0.5
            guesses.append(g)
    except Exception:
        pass
    if cfg["multistart"]:
        return guesses
    return guesses[:1]


def solve(M, cfg):
    best = None
    for p0 in initial_guesses(M, cfg):
        try:
            r = least_squares(M.resid, p0, method="trf",
                              loss=cfg["loss"],
                              f_scale=cfg["tf_scale"], max_nfev=4000)
        except Exception:
            continue
        cost = float(r.cost)
        if best is None or cost < best[0]:
            best = (cost, r)
    if best is None:
        sys.exit("[错误] 所有初值都求解失败")
    return best[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description="重力仪联合标定 (VarPro)")
    ap.add_argument("--data", default=CONFIG["data_file"])
    ap.add_argument("--out", default=CONFIG["out_dir"])
    ap.add_argument("--f0", type=float, default=CONFIG["f0"])
    ap.add_argument("--poly", type=int, default=CONFIG["poly"])
    ap.add_argument("--drift-order", type=int, default=CONFIG["drift_order"])
    ap.add_argument("--t0", type=float, default=CONFIG["t0"])
    ap.add_argument("--t1", type=float, default=CONFIG["t1"])
    ap.add_argument("--fit-x0", action="store_true")
    ap.add_argument("--loss", default=CONFIG["loss"])
    ap.add_argument("--scan-poly", action="store_true")
    ap.add_argument("--fix-slope", type=float, default=None,
                    help="外部给定的 f'(x) [ratio/nm]，钉住位移尺度")
    ap.add_argument("--slope-at", type=float, default=None,
                    help="上面的斜率在哪个 x [nm] 处取值")
    ap.add_argument("--no-multistart", action="store_true")
    ap.add_argument("--aux-lp", type=float, default=None,
                    help="环境道低通截止(Hz)，覆盖 pipeline_config."
                         "REG_AUX_LOWPASS_HZ；0 = 不滤")
    a = ap.parse_args(argv)

    cfg = dict(CONFIG)
    cfg.update(data_file=a.data, out_dir=a.out, f0=a.f0, poly=a.poly,
               drift_order=a.drift_order, t0=a.t0, t1=a.t1,
               fit_x0=a.fit_x0, loss=a.loss,
               fix_slope=a.fix_slope, slope_at=a.slope_at,
               multistart=not a.no_multistart)
    if a.aux_lp is not None:
        cfg["aux_lowpass_hz"] = float(a.aux_lp)
        cfg["_aux_lp_cli"] = True
    if cfg["loss"] != "linear":
        print(f"[注意] 使用稳健损失 {cfg['loss']}：残差被降权，"
              f"下面给出的标准误是近似的（未做三明治校正）")
    os.makedirs(cfg["out_dir"], exist_ok=True)
    _cjk()

    tag = interval_tag(cfg["data_file"])
    cfg["tag"] = tag
    if tag:
        print(f"[间隔] {tag}（输出文件名都会带这个后缀）")

    d = load_data(cfg["data_file"], cfg)
    t, tide, aux = d["t"], d["tide"], d["aux"]
    ratio_all = d["isig"] / d["iref"]

    m = t >= cfg["t0"]
    if cfg["t1"] is not None:
        m &= t <= cfg["t1"]
    t, tide, aux, ratio = t[m], tide[m], aux[m], ratio_all[m]
    t_abs = fmt_epoch(t, cfg["time_format"])
    if cfg["dedup_aux"]:
        aux, d["aux_names"] = dedup(aux, d["aux_names"])

    print("=" * 72)
    print(f"数据 {cfg['data_file']}: {len(t)} 点, dt {np.median(np.diff(t)):.0f} s, "
          f"跨度 {(t[-1] - t[0]) / 86400:.3f} 天")
    print(f"F0 = {cfg['f0']} Hz  ->  w0^2 = {(2 * np.pi * cfg['f0']) ** 2:.4f} s^-2")
    print(f"1 nm 位移 = {(2 * np.pi * cfg['f0']) ** 2 / 10:.4f} uGal;   "
          f"1 uGal = 10 nm/s^2")

    if a.scan_poly:
        print("\n[POLY 扫描]  (BIC 越小越好)")
        rows = []
        for deg in range(1, 7):
            Mm = Model(t, ratio, tide, aux, cfg["f0"], deg,
                       cfg["drift_order"], cfg["fit_x0"],
                       cfg["ridge_alpha"], cfg["fix_slope"], cfg["slope_at"])
            rr = solve(Mm, cfg)
            rss = 2.0 * rr.cost
            npar = Mm.nfree + deg + 1
            bic = len(t) * np.log(rss / len(t)) + npar * np.log(len(t))
            rows.append((deg, rss, bic))
            print(f"   POLY={deg}  RSS={rss:.6e}  BIC={bic:.2f}")
        best = min(rows, key=lambda r: r[2])
        print(f"   -> BIC 选择 POLY={best[0]}")
        cfg["poly"] = best[0]

    M = Model(t, ratio, tide, aux, cfg["f0"], cfg["poly"],
              cfg["drift_order"], cfg["fit_x0"], cfg["ridge_alpha"],
              cfg["fix_slope"], cfg["slope_at"])
    res = solve(M, cfg)

    p = res.x
    x = M.x_of(p)
    a_coef, F = M.fit_a(x)
    eps = F @ a_coef - ratio

    q = np.concatenate([p, a_coef])
    J = numerical_jac(M.full_resid, q)
    rss = float(eps @ eps)

    cn = np.linalg.norm(J, axis=0)
    cn[cn == 0] = 1.0
    Jc = J / cn
    try:
        sv = np.linalg.svd(Jc, compute_uv=False)
        rank = int((sv > sv[0] * 1e-10).sum())
    except np.linalg.LinAlgError:
        rank = Jc.shape[1]
    dof = max(M.n - rank, 1)
    s2 = rss / dof
    cov_theta = s2 * np.linalg.pinv(Jc.T @ Jc, rcond=1e-12)
    cov = cov_theta / np.outer(cn, cn)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    if rank < Jc.shape[1]:
        print(f"[注意] Jacobian 秩 {rank} < 参数个数 {Jc.shape[1]}："
              f"存在不可辨识方向（如 x0 与 f(x) 的多项式平移），"
              f"相关参数的标准误只对可辨识组合有意义")

    cov_p = cov[:M.nfree, :M.nfree]
    var_model = np.einsum("ij,jk,ik->i", M.Jx_static, cov_p, M.Jx_static)
    sig_model = np.sqrt(np.clip(var_model, 0, None))

    dfdx = np.column_stack([k * a_coef[k] * x ** (k - 1)
                            for k in range(1, M.deg + 1)]).sum(axis=1)
    w0_2 = M.w0_2
    to_ugal = w0_2 / 10.0
    small = np.abs(dfdx) < 1e-3 * np.median(np.abs(dfdx))
    if small.any():
        print(f"[警告] f'(x) 在 {int(small.sum())} 个点上接近 0，"
              f"这些点的 sigma_resid 不可靠（已置为 nan）")
    sig_resid = np.where(small, np.nan, np.abs(eps) / np.abs(dfdx))

    rms_x_model = float(np.sqrt(np.mean(sig_model ** 2)))
    ok = ~np.isnan(sig_resid)
    rms_x_resid = float(np.sqrt(np.mean(sig_resid[ok] ** 2)))
    rms_x_allpara = float(np.sqrt(np.mean(sig_model[ok] ** 2 + sig_resid[ok] ** 2)))

    cc = float(np.corrcoef(F @ a_coef, ratio)[0, 1])
    print("=" * 72)
    print(f"联合标定完成 (VarPro): 非线性参数 {M.nfree} 个, "
          f"线性参数 f(x) {M.deg + 1} 个, Jacobian 秩 {rank}, dof {dof}")
    print(f"  corr(model, data)  = {cc:.8f}")
    print(f"  RMS(ratio)         = {np.sqrt(rss / M.n):.3e}")
    print(f"  RMS(x) 数据散布    = {rms_x_resid:.4f} nm = {rms_x_resid * to_ugal:.2f} uGal")
    print(f"  RMS(x) 参数不确定度= {rms_x_model:.4f} nm = {rms_x_model * to_ugal:.2f} uGal")
    print(f"  RMS(x) 合计        = {rms_x_allpara:.4f} nm = {rms_x_allpara * to_ugal:.2f} uGal")
    print(f"  x 范围             = {x.min():.2f} .. {x.max():.2f} nm")
    print("=" * 72)

    e = p[:M.nd]
    Pu = np.polynomial.Polynomial(np.concatenate([[0.0], e]))
    Ptv = Pu(np.polynomial.Polynomial(
        [-M.tv_mean / M.half, 1.0 / M.half]))
    d_tv = np.zeros(M.nd + 1)
    d_tv[:len(Ptv.coef)] = Ptv.coef
    drift_tv = P_tv_eval = np.polynomial.Polynomial(d_tv)(M.tv)

    sub = np.polynomial.Polynomial([-M.tv_mean / M.half, 1.0 / M.half])
    cols = []
    for i in range(M.nd):
        pc = np.polynomial.Polynomial(
            np.concatenate([[0.0], np.eye(M.nd)[i]]))(sub).coef
        v = np.zeros(M.nd + 1)
        v[:len(pc)] = pc
        cols.append(v[:M.nd + 1])
    Mb = np.column_stack(cols)
    cov_d = Mb @ cov[:M.nd, :M.nd] @ Mb.T
    se_d = np.sqrt(np.clip(np.diag(cov_d), 0, None))

    rows = []
    for k in range(1, M.nd + 1):
        rows.append((f"d{k}", f"drift tv^{k} coefficient (nm/day^{k})",
                     d_tv[k], se_d[k]))
    for j, nm in enumerate(d["aux_names"]):
        i = M.nd + j
        rows.append((f"c_{nm}", f"{nm} coefficient (nm/std)", p[i], se[i]))
        rows.append((f"c_{nm}/std", f"{nm} coefficient (nm per {nm} unit)",
                     p[i] / M.aux_s[j], se[i] / M.aux_s[j]))
    for k in range(M.deg + 1):
        rows.append((f"a{k}", f"f(x) x^{k} coefficient (ratio/nm^{k})",
                     a_coef[k], se[M.nfree + k]))
    if M.fit_x0:
        rows.append(("x0", "x0 offset (nm, not identifiable vs f(x))",
                     p[M.nd + M.naux], se[M.nd + M.naux]))

    def tv_of(v, s):
        return v / s if s > 0 else float("nan")

    with open(tagged(cfg["out_dir"], "calib_coefficients", tag, "csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "description", "value", "std_err", "t_value"])
        for nm, de, v, s in rows:
            w.writerow([nm, de, "%.10g" % v, "%.6g" % s, "%.3f" % tv_of(v, s)])

    js = dict(
        model="ratio = f(x), x = x0 + sum d_k*tv^k + tide/w0^2 + sum c_j*aux_j",
        f0=cfg["f0"], w0_2=w0_2, poly=M.deg, drift_order=M.nd,
        n_points=M.n, rank=rank, dof=dof, fit_x0=M.fit_x0, loss=cfg["loss"],
        units=dict(tide="nm/s^2", x="nm", ratio="dimensionless",
                   to_ugal_nm=to_ugal, note="1 uGal = 10 nm/s^2"),
        rms=dict(ratio=float(np.sqrt(rss / M.n)),
                 x_resid_nm=rms_x_resid, x_model_nm=rms_x_model,
                 x_total_nm=rms_x_allpara,
                 x_resid_ugal=rms_x_resid * to_ugal,
                 x_model_ugal=rms_x_model * to_ugal,
                 x_total_ugal=rms_x_allpara * to_ugal),
        coefficients={nm: dict(value=float(v), std_err=float(s),
                               description=de) for nm, de, v, s in rows},
        aux_mean={nm: float(v) for nm, v in zip(d["aux_names"], M.aux_m)},
        aux_std={nm: float(v) for nm, v in zip(d["aux_names"], M.aux_s)},
    )
    with open(tagged(cfg["out_dir"], "calib_coefficients", tag, "json"), "w",
              encoding="utf-8") as f:
        json.dump(js, f, indent=2, ensure_ascii=False)

    x_ugal = x * to_ugal
    with open(tagged(cfg["out_dir"], "calib_x", tag, "csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "t_abs", "t_hour", "x_nm", "x_uGal",
                    "sigma_model_nm", "sigma_resid_nm", "ratio_model", "resid_I"])
        for i in range(M.n):
            w.writerow(["%.1f" % t[i], t_abs[i], "%.5f" % ((t[i] - t[0]) / 3600.0),
                        "%.6f" % x[i], "%.6f" % x_ugal[i],
                        "%.6g" % sig_model[i],
                        "" if np.isnan(sig_resid[i]) else "%.6g" % sig_resid[i],
                        "%.8f" % (F @ a_coef)[i], "%.6g" % eps[i]])

    xs = np.linspace(x.min(), x.max(), 500)
    Is = M.fmat(xs) @ a_coef
    with open(tagged(cfg["out_dir"], "calib_curve", tag, "csv"), "w",
              encoding="utf-8") as f:
        f.write("# x_nm x_uGal I_ratio  f0=%.4f\n" % cfg["f0"])
        for k in range(len(xs)):
            f.write("%.5f %.5f %.8f\n" % (xs[k], xs[k] * to_ugal, Is[k]))

    L = []
    w = L.append
    w("=" * 78)
    w("calib.py — 联合标定汇总 (VarPro)")
    w("=" * 78)
    w(f"数据        : {cfg['data_file']}  {M.n} 点  跨度 {(t[-1]-t[0])/86400:.3f} 天")
    w(f"F0          : {cfg['f0']} Hz   w0^2 = {w0_2:.4f} s^-2")
    w(f"             1 nm 位移 = {to_ugal:.4f} uGal;  1 uGal = 10 nm/s^2")
    w(f"模型        : ratio = f(x), f 为 {M.deg} 次多项式")
    w(f"              x = x0 + sum d_k*tv^k + tide/w0^2 + sum c_j*aux_j")
    w(f"漂移阶数    : {M.nd}   x0 参与拟合: {M.fit_x0}   损失: {cfg['loss']}")
    w(f"辅助道      : {', '.join(d['aux_names']) if d['aux_names'] else '(无)'}")
    w("")
    w("拟合质量")
    w("-" * 78)
    w(f"  corr(model,data)     = {cc:.8f}")
    w(f"  RMS(I_sig/I_ref)     = {np.sqrt(rss/M.n):.3e}")
    w(f"  RMS(x) 数据散布      = {rms_x_resid:8.4f} nm = {rms_x_resid*to_ugal:8.2f} uGal")
    w(f"  RMS(x) 参数不确定度  = {rms_x_model:8.4f} nm = {rms_x_model*to_ugal:8.2f} uGal")
    w(f"  RMS(x) 合计          = {rms_x_allpara:8.4f} nm = {rms_x_allpara*to_ugal:8.2f} uGal")
    w(f"  x 范围               = {x.min():.2f} .. {x.max():.2f} nm "
      f"({x.min()*to_ugal:.1f} .. {x.max()*to_ugal:.1f} uGal 等效)")
    w("")
    w("漂移 (x_drift = sum_{k>=1} d_k tv^k, tv = (t - t0)/86400 [天])")
    w("-" * 78)
    w(f"  d0 (常数项) = {d_tv[0]: .6e} ± {se_d[0]:.3e} nm "
      f"(只是位移零点, 形状上无意义)")
    for k in range(1, M.nd + 1):
        w(f"  d{k} (tv^{k}) = {d_tv[k]: .6e} ± {se_d[k]:.3e} nm/day^{k}"
          f"   t = {tv_of(d_tv[k], se_d[k]):8.2f}")
    dr = np.polynomial.Polynomial(d_tv)(M.tv)
    w(f"  漂移 excursion = {dr[0]:+.3f} -> {dr[-1]:+.3f} nm "
      f"(span {dr[-1]-dr[0]:+.3f} nm = {(dr[-1]-dr[0])*to_ugal:+.1f} uGal)")
    if M.nd > 1:
        ccm = np.corrcoef(M.uB, rowvar=False)
        w("  漂移基相关矩阵 (u^1..u^%d):" % M.nd)
        for i in range(M.nd):
            w("    " + " ".join("%+8.4f" % ccm[i, j] for j in range(M.nd)))
    w("")
    w("辅助道系数")
    w("-" * 78)
    for j, nm in enumerate(d["aux_names"]):
        i = M.nd + j
        w(f"  {nm:<8s} {p[i]: .4f} ± {se[i]:.4f} nm/std"
          f"   (= {p[i]/M.aux_s[j]: .4f} nm/{nm}单位)  t = {tv_of(p[i], se[i]):8.2f}")
    w("")
    w(f"f(x) 多项式系数 (deg {M.deg})")
    w("-" * 78)
    for k in range(M.deg + 1):
        w(f"  a{k} = {a_coef[k]: .8e} ± {se[M.nfree+k]:.3e}")
    w(f"  f'(x) 范围 = {dfdx.min():.4e} .. {dfdx.max():.4e}  "
      f"(全区间同号: {bool((dfdx>0).all() or (dfdx<0).all())})")
    w("")
    w("提示")
    w("-" * 78)
    if cfg["fix_slope"] is None:
        w("  * 【关键】f(x) 是自由多项式 => 模型对 x 的仿射变换不变：")
        w("      x -> λx, f(x) -> f(x/λ) 给出完全相同的残差。")
        w("    因此**位移尺度 λ 完全不可辨识**，x 的尺度是由模型里的")
        w("    'tide/w0^2' 这一项假设出来的，不是从数据测出来的。")
        w("    后果：下游 G = S*x - drift - SUM n_i*var_i 与理论潮汐的比较")
        w("    是恒等式。要真正测量，需用 --fix-slope 从外部钉住 f 的尺度")
        w("    （干涉条纹周期 λ/2、已知位移台阶、或已知灵敏度）。")
        w("    详见 check_identifiability.py 与 out/fig_identifiability.png。")
    else:
        w("  * 已用 --fix-slope %.6e @ x=%.3f nm 从外部钉住 f 的尺度，"
          % (cfg["fix_slope"], cfg["slope_at"] if cfg["slope_at"] is not None
             else float(np.median(x))))
        w("    此时位移尺度可辨识，下游 G 与理论潮汐的比较是有意义的检验。")
    w("  * x0 与 f(x) 多项式完全不可辨识（x 平移可由重新展开 f 精确补偿），")
    w("    默认不拟合 x0；绝对位移零点本身没有物理意义，只有变化量有意义。")
    w("  * RMS(x) 的两种含义不同：'数据散布'是数据点相对拟合曲线的散布，")
    w("    '参数不确定度'是拟合参数误差传播到 x(t) 的误差；下游回归只用 x(t)，")
    w("    真正重要的是后者（本数据远小于前者）。")
    w("  * 所有量都以 nm 与 uGal 双单位给出；tide 列按 nm/s^2 解释。")
    w("=" * 78)
    txt = "\n".join(L)
    print(txt)
    with open(tagged(cfg["out_dir"], "calib_summary", tag, "txt"), "w",
              encoding="utf-8") as f:
        f.write(txt + "\n")

    fig, ax = plt.subplots(3, 1, figsize=(12, 13))
    axx = ax[0]
    axx.plot(x, ratio, ".", ms=1.5, alpha=0.3, color="#1f6fb4", label="数据")
    axx.plot(xs, Is, "-", lw=1.8, color="#d95f02", label=f"f(x) 拟合 (deg {M.deg})")
    axx.set_xlabel("位移 x / nm")
    axx.set_ylabel("I_sig/I_ref")
    axx.set_title(f"(a) 光强-位移响应  (RMS(x) = {rms_x_resid:.3f} nm "
                  f"= {rms_x_resid*to_ugal:.2f} µGal)")
    axx.legend(fontsize=9); axx.grid(alpha=0.3)

    axx = ax[1]
    axx.plot((t - t[0]) / 3600.0, eps / np.abs(dfdx) * to_ugal, lw=0.8,
             color="#7b3294")
    axx.axhline(0, color="k", lw=0.6)
    rmsu = rms_x_resid * to_ugal
    for s_, ls in [(1, "--"), (2, ":")]:
        axx.axhline(s_ * rmsu, color="gray", lw=0.7, ls=ls)
        axx.axhline(-s_ * rmsu, color="gray", lw=0.7, ls=ls)
    axx.set_xlabel("时间 / 小时")
    axx.set_ylabel("位移残差 / µGal")
    axx.set_title(f"(b) 位移残差（µGal）  RMS = {rmsu:.2f} µGal")
    axx.grid(alpha=0.3)

    axx = ax[2]
    axx.plot((t - t[0]) / 3600.0, x, lw=0.9, color="#1f6fb4", label="x(t) 位移")
    ax2 = axx.twinx()
    ax2.plot((t - t[0]) / 3600.0, tide / w0_2, lw=0.9, alpha=0.7,
             color="#d95f02", label="tide/w0²")
    axx.set_xlabel("时间 / 小时")
    axx.set_ylabel("x / nm", color="#1f6fb4")
    ax2.set_ylabel("tide/w0² / nm", color="#d95f02")
    ax2.grid(False)
    axx.set_title("(c) 位移 x(t) 与理论潮汐位移分量")
    fig.tight_layout()
    fig_png = tagged(cfg["out_dir"], "calib_fig", tag, "png")
    fig.savefig(fig_png, dpi=140)
    plt.close(fig)

    resid_ug = eps / np.abs(dfdx) * to_ugal
    fig_data = tagged(cfg["out_dir"], "figdata_calib", tag, "csv")
    with open(fig_data, "w", newline="", encoding="utf-8") as f:
        f.write("# All data behind calib_fig (panel a/b/c, one row per point)\n")
        f.write("# t_abs is local absolute time, t_s/t_hour are relative\n")
        f.write("# panel_a (scatter) : x_nm, ratio_data\n")
        f.write("# panel_a (curve)   : see the block at the end of this file\n")
        f.write("# panel_b           : t_hour (relative hours), resid_x_uGal\n")
        f.write("# panel_c           : x_nm, tide_over_w0sq_nm\n")
        w = csv.writer(f)
        w.writerow(["t_s", "t_abs", "t_hour", "x_nm", "x_uGal", "ratio_data",
                    "ratio_fit", "resid_x_nm", "resid_x_uGal",
                    "sigma_model_nm", "sigma_resid_nm",
                    "tide_ns2", "tide_over_w0sq_nm"])
        fit = F @ a_coef
        for i in range(M.n):
            w.writerow(["%.1f" % t[i], t_abs[i],
                        "%.6f" % ((t[i] - t[0]) / 3600.0),
                        "%.8g" % x[i], "%.8g" % (x[i] * to_ugal),
                        "%.8g" % ratio[i], "%.8g" % fit[i],
                        "%.8g" % (eps[i] / np.abs(dfdx[i])),
                        "%.8g" % resid_ug[i],
                        "%.8g" % sig_model[i],
                        "" if np.isnan(sig_resid[i]) else "%.8g" % sig_resid[i],
                        "%.8g" % tide[i], "%.8g" % (tide[i] / w0_2)])
        w.writerow([])
        w.writerow(["# fitted curve for panel_a: x_nm, x_uGal, ratio_fit"])
        w.writerow(["x_nm", "x_uGal", "ratio_fit"])
        for k in range(len(xs)):
            w.writerow(["%.8g" % xs[k], "%.8g" % (xs[k] * to_ugal),
                        "%.10g" % Is[k]])

    print(f"\n[完成] {tag or ''} 标定输出：")
    for nm in ("calib_x", "calib_coefficients", "calib_curve", "calib_summary",
               "calib_fig", "figdata_calib"):
        for ext in ("csv", "json", "txt", "png"):
            q = tagged(cfg["out_dir"], nm, tag, ext)
            if os.path.exists(q):
                print("   %s" % q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
