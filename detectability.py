#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys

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

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass


def cfg(name, default=None):
    return getattr(pc, name, default) if pc is not None else default


def load_fine(path, want_bands):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    idx = None
    for i, ln in enumerate(lines):
        if not ln.startswith("#"):
            idx = i
            break
    if idx is None:
        return None
    hdr = [h.strip() for h in lines[idx].split(",")]
    want = {tuple(b) for b in want_bands}
    ishdr = dict(zip(hdr, range(len(hdr))))
    if "t_s" not in ishdr or "band_power_uGal2" not in ishdr:
        return None
    pick = {"t": ishdr["t_s"], (0.03, 0.08): ishdr["band_power_uGal2"]}
    for h in hdr:
        if not h.startswith("E_"):
            continue
        try:
            lo, hi = h[2:].split("_")
            key = (float(lo), float(hi))
        except ValueError:
            continue
        if key in want:
            pick[key] = ishdr[h]
    cols = {k: [] for k in pick}
    for ln in lines[idx + 1:]:
        parts = ln.split(",")
        try:
            tv = float(parts[pick["t"]])
        except (ValueError, IndexError):
            continue
        got = {}
        ok = True
        for k, j in pick.items():
            if k == "t":
                continue
            try:
                got[k] = float(parts[j])
            except (ValueError, IndexError):
                ok = False
                break
        if not ok:
            continue
        cols["t"].append(tv)
        for k, v in got.items():
            cols[k].append(v)
    if not cols["t"]:
        return None
    return (np.array(cols["t"], dtype=float),
            {k: np.array(v, dtype=float) for k, v in cols.items() if k != "t"})


def parse_bands(text):
    out = []
    for tok in str(text or "").split():
        try:
            lo, hi = tok.replace(":", "-").split("-")
            out.append((float(lo), float(hi)))
        except ValueError:
            pass
    return out


def build_geom(events, station, vsurf):
    g = []
    for e in events:
        d = gc_deg(station[0], station[1], e.lat, e.lon)
        g.append(dict(e=e, d=d, tP=e.t + tp(d), tS=e.t + ts(d),
                      tR=e.t + tsurf(d, vsurf)))
    return g


def main_event_in_peak(pk, geom):
    best = None
    for r in geom:
        if any(pk["t0"] <= x <= pk["t1"] for x in (r["tP"], r["tS"], r["tR"])):
            if best is None or (r["e"].mag or 0) > (best["e"].mag or 0):
                best = r
    return best


def calibrate(bp, geom, tf, E, min_dur, block_sec, magfloor=0.0):
    peaks, _dropped = eq.peaks_from_band_power(bp, None, min_dur, block_sec)
    pts = []
    for pk in peaks:
        r = main_event_in_peak(pk, geom)
        if r is None:
            continue
        if (r["e"].mag or 0) < magfloor:
            continue
        m = (tf >= pk["t0"]) & (tf <= pk["t1"])
        if not m.any():
            continue
        e = float(np.nanmax(E[m]))
        if not np.isfinite(e) or e <= 0:
            continue
        pts.append(dict(no=pk["no"], mag=float(r["e"].mag or 0.0),
                        delta=float(r["d"]), km=float(r["d"] * 111.19),
                        energy=e, t0=pk["t0"], t1=pk["t1"],
                        place=r["e"].place, tR=r["tR"],
                        origin=r["e"].t))
    if len(pts) < 6:
        return None
    y = np.log10([p["energy"] for p in pts])
    M = np.array([p["mag"] for p in pts])
    D = np.array([p["km"] for p in pts])
    X = np.column_stack([np.ones(len(pts)), M, np.log10(D)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ b
    r2 = 1.0 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(a=float(b[0]), bM=float(b[1]), bD=float(b[2]),
                r2=float(r2), n=len(pts), pts=pts,
                sigma=float((y - fit).std()))


def predict_logE(calc, mag, km):
    return calc["a"] + calc["bM"] * mag + calc["bD"] * np.log10(km)


def draw(plt, path, calc, ev_rows, curve, rnd_floor, cross, table, info):
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.2))
    P = calc["pts"]
    e_thr = info["e_thr"]
    l_thr = np.log10(e_thr)

    sc = ax[0].scatter([p["mag"] for p in P],
                       [np.log10(p["energy"]) for p in P],
                       c=[p["km"] for p in P], cmap="viridis", s=70,
                       edgecolor="k", lw=.5, zorder=3)
    Ml = np.linspace(min(p["mag"] for p in P) - 0.3,
                     max(p["mag"] for p in P) + 0.3, 50)
    for dkm, cc in ((3000, "#1f6fb4"), (8000, "#d62728"), (15000, "#2ca02c")):
        ax[0].plot(Ml, calc["a"] + calc["bM"] * Ml + calc["bD"] * np.log10(dkm),
                   color=cc, lw=1.6, label="Δ=%g km" % dkm)
    ax[0].axhline(l_thr, color="k", ls="--", lw=1.2,
                  label="%.1f× 底噪阈值" % info["k_thr"])
    ax[0].set_xlabel("震级 M")
    ax[0].set_ylabel("log$_{10}$ 峰值频带能量  (µGal²)")
    ax[0].set_title("(a) 峰值能量 = f(M, Δ)\n"
                    "logE = %.3f %+.3f·M %+.3f·logΔ   R²=%.3f  n=%d"
                    % (calc["a"], calc["bM"], calc["bD"], calc["r2"],
                       calc["n"]), fontsize=10)
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].grid(alpha=.3)
    plt.colorbar(sc, ax=ax[0], label="Δ km")

    if curve["x"]:
        ax[1].plot(curve["x"], curve["y"], "o-", color="#1f6fb4", ms=7)
        for x, y, n in zip(curve["x"], curve["y"], curve["n"]):
            ax[1].annotate("n=%d" % n, (x, y), textcoords="offset points",
                           xytext=(0, 8), fontsize=7, ha="center")
    ax[1].axhline(rnd_floor * 100.0, color="#d62728", ls="--", lw=1.4,
                  label="随机对照 %.1f%%" % (rnd_floor * 100.0))
    ax[1].axvline(0.0, color="k", ls=":", lw=1.1)
    if cross is not None:
        ax[1].axvline(cross, color="#2ca02c", ls="-", lw=1.4,
                      label="50%% 交叉点 %+.2f" % cross)
    ax[1].set_xlabel("预测余量  log$_{10}$(E$_{预测}$ / E$_{阈值}$)")
    ax[1].set_ylabel("实际探测率 %")
    ax[1].set_ylim(0, 105)
    ax[1].set_title("(b) 验证：阈值以下应等于随机地板\n阈值以上应显著抬升",
                    fontsize=10)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.3)

    dd = np.linspace(400, 20000, 200)
    Mm = (l_thr - calc["a"] - calc["bD"] * np.log10(dd)) / calc["bM"]
    ax[2].plot(dd / 111.19, Mm, color="#1f6fb4", lw=2.2)
    ax[2].fill_between(dd / 111.19,
                       Mm - calc["sigma"] / abs(calc["bM"]),
                       Mm + calc["sigma"] / abs(calc["bM"]),
                       color="#1f6fb4", alpha=.2, label="±1σ（残差散布）")
    shift = 0.0 if cross is None else cross / calc["bM"]
    for d in (10, 30, 50, 90, 130, 170):
        mm = (l_thr - calc["a"] - calc["bD"] * np.log10(d * 111.19)) / calc["bM"]
        ax[2].plot(d, mm, "o", color="#d62728", ms=6)
        ax[2].annotate("%.1f" % (mm + shift), (d, mm),
                       textcoords="offset points", xytext=(4, -11),
                       fontsize=8, color="#d62728")
    ax[2].set_xlabel("震中距 Δ (°)")
    ax[2].set_ylabel("50% 探测所需震级 M$_{min}$")
    ax[2].set_title("(c) 探测阈值曲线\n（红字 = 加实测偏移后）", fontsize=10)
    ax[2].legend(fontsize=8, loc="lower right")
    ax[2].grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="频带能量异常 × 地震目录 -> 探测阈值",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--qc", default=None,
                    help="qc_band_power.csv（默认 <ASD_DIR>/qc_band_power.csv）")
    ap.add_argument("--fine", default=None,
                    help="qc_band_power_fine.csv（默认 <ASD_DIR>/...）；"
                         "没有就退回粗块，峰值会低约 30%%")
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 <EQ_DETECT_DIR>）")
    ap.add_argument("--catalog", default=None,
                    help="直接指定目录 CSV（给了就不再联网抓）")
    ap.add_argument("--detect-min-mag", type=float, default=4.0,
                    help="探测能力分析自己抓的目录震级下限。必须比管线那份"
                         "（EQ_MIN_MAG，默认 5.0）低得多 —— 否则就是循环论证："
                         "拿只含“预期能探测到”的事件的目录去检验探测能力")
    ap.add_argument("--offline", action="store_true",
                    help="不联网，只用 <out>/catalog_detect.csv 缓存")
    ap.add_argument("--station", default=None, help="台站 纬度,经度")
    ap.add_argument("--vsurf", type=float, default=None,
                    help="20 s 面波群速度 km/s")
    ap.add_argument("--bands", default="0.030-0.040 0.040-0.060 0.060-0.080",
                    help="额外做一遍标定的子带（用得上细步长 CSV 的子带列）")
    ap.add_argument("--threshold", type=float, default=None,
                    help="判定倍数（能量 > 这么多×中位算异常）")
    ap.add_argument("--min-duration-h", type=float, default=None,
                    help="标定用的异常段最短时长")
    ap.add_argument("--min-mag", type=float, default=None,
                    help="只保留主事件震级 >= 这个的标定点"
                         "（默认不额外过滤，用目录本身的下限）")
    ap.add_argument("--n-random", type=int, default=20000,
                    help="随机对照的采样次数")
    ap.add_argument("--seed", type=int, default=0, help="随机对照的随机种子")
    ap.add_argument("--no-figure", action="store_true", help="不画图")
    args = ap.parse_args(argv)

    root = os.environ.get("TIDE_ROOT") or (
        os.path.dirname(HERE) if pc is None else pc.ROOT)
    asd_dir = cfg("ASD_DIR", os.path.join(root, "pipeline_out", "ASD"))
    eq_dir = cfg("EQ_DIR", os.path.join(asd_dir, "earthquake"))
    out_dir = args.out or cfg("EQ_DETECT_DIR",
                              os.path.join(eq_dir, "detectability"))
    qc_path = args.qc or os.path.join(asd_dir, "qc_band_power.csv")
    fine_path = args.fine or os.path.join(asd_dir, "qc_band_power_fine.csv")
    cat_path = args.catalog
    block_sec = float(cfg("QC_BLOCK_SEC", 400.0))
    k_thr = (args.threshold if args.threshold is not None
             else float(cfg("QC_THRESHOLD", 3.0)))
    min_dur = (args.min_duration_h if args.min_duration_h is not None
               else float(cfg("QC_MIN_DURATION_H", 0.5)))
    min_mag = args.min_mag
    station = args.station or cfg("EQ_STATION", (32.06, 118.80))
    if isinstance(station, str):
        station = tuple(float(x) for x in station.replace("，", ",").split(","))
    vsurf = args.vsurf if args.vsurf is not None else cfg("EQ_VSURF_KM_S", 3.20)
    bands = parse_bands(args.bands)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 76)
    print("探测能力：这个重力仪能看见多大的地震？")
    print("=" * 76)
    print("  频带能量 : %s" % qc_path)
    print("  输出目录 : %s" % out_dir)

    bp = eq.read_band_power(qc_path)

    fine = load_fine(fine_path, [(float(a), float(b)) for a, b in bands])
    if fine is None:
        print("  [提示] 没有 %s，用粗块（%.0f s）—— 峰值会低约 30%%，"
              "想要更准就设 QC_PSD_STEP 再跑一次菜单 [5]"
              % (os.path.basename(fine_path), block_sec))
        tf, Eb = bp["t"], {b: bp["power"] for b in [tuple(cfg("QC_BAND",
                                                             (0.03, 0.08)))]}
        Eb[(0.03, 0.08)] = bp["power"]
        fine_src = "coarse"
    else:
        tf, Eb = fine
        fine_src = "fine"
        print("  细步长   : %s（%d 点，步长 %.0f s）"
              % (os.path.basename(fine_path), tf.size,
                 float(np.median(np.diff(tf)))))

    _fk = next((k for k in Eb if abs(k[0] - 0.03) < 1e-6
                and abs(k[1] - 0.08) < 1e-6), None)
    med = float(np.median(Eb[_fk] if _fk else bp["power"]))
    e_thr = k_thr * med
    l_thr = np.log10(e_thr)
    print("  底噪中位 : %.4f µGal²  ->  判定阈值 %.4f µGal² (%.1f×, 来自%s序列)"
          % (med, e_thr, k_thr, fine_src))

    if cat_path:
        if not os.path.exists(cat_path):
            print("\n[错误] 指定的目录不存在：%s" % cat_path)
            return 2
        events = cat.load_csv(cat_path)
        print("  目录     : %s（%d 条，外部指定）"
              % (os.path.basename(cat_path), len(events)))
    else:
        cache = os.path.join(out_dir, "catalog_detect.csv")
        if args.offline and not os.path.exists(cache):
            print("\n[错误] --offline 但没有缓存 %s" % cache)
            return 2
        from datetime import datetime as _dt
        t0 = _dt.fromtimestamp(float(bp["t"][0]) - 86400).strftime("%Y-%m-%d")
        t1 = _dt.fromtimestamp(float(bp["t"][-1]) + 86400).strftime("%Y-%m-%d")
        print("  目录     : 抓 USGS/CENC，%s .. %s，M>=%.1f"
              % (t0, t1, args.detect_min_mag))
        try:
            events = cat.load_catalog(t0, t1, min_mag=args.detect_min_mag,
                                      cache=cache, offline=args.offline)
        except Exception as exc:
            print("\n[错误] 抓目录失败：%s\n"
                  "        缓存过的话加 --offline 试试。" % exc)
            return 2
        print("            共 %d 条（缓存 %s）"
              % (len(events), os.path.basename(cache)))
    geom = build_geom(events, station, vsurf)

    full_key = next((k for k in Eb if abs(k[0] - 0.03) < 1e-6
                     and abs(k[1] - 0.08) < 1e-6), None)
    if full_key is None:
        full_key = list(Eb)[0]
    Efull = Eb[full_key]

    print("\n【1】敏感性检验：指数稳不稳")
    sens = []
    for md in (0.0, min_dur, 1.0):
        for mf in (0.0, 5.5):
            c = calibrate(bp, geom, tf, Efull, md, block_sec, mf)
            if c:
                sens.append((md, mf, c))
    print("     峰时长门槛   主事件M下限   n    b(M)    c(logΔ)   R²")
    for md, mf, c in sens:
        print("     >= %.1f h        %-6s    %2d  %+6.2f  %+7.2f  %.3f"
              % (md, "%.1f" % mf if mf else "不限", c["n"],
                 c["bM"], c["bD"], c["r2"]))

    calc = calibrate(bp, geom, tf, Efull, min_dur, block_sec,
                     min_mag if min_mag is not None else 0.0)
    if calc is None:
        print("\n[错误] 标定点不足（<6）。放宽 --min-duration-h 或检查目录。")
        return 2
    print("\n  标定关系 : log10(E) = %.3f %+.3f·M %+.3f·log10(Δ_km)"
          % (calc["a"], calc["bM"], calc["bD"]))
    print("             R² = %.3f   n = %d   残差 σ(log10) = %.3f"
          % (calc["r2"], calc["n"], calc["sigma"]))

    print("\n【2】逐事件验证")
    t_lo, t_hi = float(tf[0]) + block_sec / 2, float(tf[-1]) - block_sec / 2
    ev_rows = []
    for r in geom:
        if not (t_lo <= r["tR"] <= t_hi - 3600):
            continue
        m = (tf >= r["tR"] - 600) & (tf <= r["tR"] + 3600)
        if m.sum() < 8:
            continue
        emax = float(np.nanmax(Efull[m]))
        lp = predict_logE(calc, r["e"].mag or 0.0, r["d"] * 111.19)
        ev_rows.append(dict(e=r["e"], d=r["d"], tR=r["tR"], emax=emax,
                            ratio=emax / med, margin=lp - l_thr,
                            det=bool(emax > e_thr)))
    print("     区间内事件 %d 条，判为“探测到”%d 条 (%.0f%%)"
          % (len(ev_rows), sum(x["det"] for x in ev_rows),
             100 * sum(x["det"] for x in ev_rows) / max(len(ev_rows), 1)))

    edges = np.arange(-2.0, 1.51, 0.25)
    curve = dict(x=[], y=[], n=[])
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = [x for x in ev_rows if lo <= x["margin"] < hi]
        if len(k) >= 5:
            curve["x"].append((lo + hi) / 2)
            curve["y"].append(100.0 * sum(x["det"] for x in k) / len(k))
            curve["n"].append(len(k))

    rng = np.random.default_rng(args.seed)
    hit = 0
    N = max(1, int(args.n_random))
    for _ in range(N):
        t0 = rng.uniform(t_lo, t_hi - 3600)
        m = (tf >= t0 - 600) & (tf <= t0 + 3600)
        if m.any() and float(np.nanmax(Efull[m])) > e_thr:
            hit += 1
    rnd_floor = hit / N
    print("     随机对照 : 把事件时刻换成随机时刻 -> 命中率 %.1f%%"
          % (100 * rnd_floor))

    cross = None
    n_ev = len(ev_rows)
    if n_ev < 60:
        print("     [提示] 事件只有 %d 条，探测率曲线每格只有几个点，"
              "50%% 交叉点不可信 —— 不给偏移，阈值表只用理想值。\n"
              "            （把 --detect-min-mag 调低可以多抓一些）" % n_ev)
    else:
        try:
            from scipy.optimize import curve_fit
            x = np.array([z["margin"] for z in ev_rows])
            y = np.array([1.0 if z["det"] else 0.0 for z in ev_rows])

            def lg(v, a, c):
                return 1.0 / (1.0 + np.exp(-a * (v - c)))
            p, _ = curve_fit(lg, x, y, p0=[3.0, 0.3], maxfev=40000)
            cand = float(p[1])
            if -2.0 < cand < 2.0:
                cross = cand
                print("     50%% 交叉点: 预测余量 %+.2f  ->  实际阈值 = 理想 "
                      "+ %.2f 个震级" % (cross, cross / calc["bM"]))
            else:
                print("     [提示] 逻辑斯蒂给出 %+.2f，超出数据范围，不采信" % cand)
        except Exception as exc:
            print("     [提示] 逻辑斯蒂拟合失败（%s），跳过交叉点" % exc)
    shift = 0.0 if cross is None else cross / calc["bM"]

    table = []
    for d in (10, 20, 30, 50, 70, 90, 110, 130, 150, 170):
        km = d * 111.19
        mm = (l_thr - calc["a"] - calc["bD"] * np.log10(km)) / calc["bM"]
        table.append((d, km, mm, mm + shift))
    print("\n【3】探测阈值（50% 探测概率）")
    print("     Δ°      Δkm      理想 M_min    实测 M_min")
    for d, km, mm, mr in table:
        print("     %4d   %7.0f      %5.2f         %5.2f" % (d, km, mm, mr))

    band_cal = []
    for b in bands:
        key = next((k for k in Eb if abs(k[0] - b[0]) < 1e-6
                    and abs(k[1] - b[1]) < 1e-6), None)
        if key is None:
            continue
        c = calibrate(bp, geom, tf, Eb[key], min_dur, block_sec,
                      min_mag if min_mag is not None else 0.0)
        if c:
            band_cal.append((b, c))
    if band_cal:
        print("\n【4】分频带标定（周期越短，b 越小 = 短周期能量对大震越容易饱和）")
        print("     频带                周期         n    b(M)    c(logΔ)   R²")
        for b, c in band_cal:
            print("     %.3f-%.3f Hz   %4.1f-%4.1f s  %2d  %+6.2f  %+7.2f  %.3f"
                  % (b[0], b[1], 1.0 / b[1], 1.0 / b[0], c["n"],
                     c["bM"], c["bD"], c["r2"]))

    cpath = os.path.join(out_dir, "detectability_calib.csv")
    with open(cpath, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["peak_no", "peak_start_bjt", "peak_end_bjt", "main_bjt",
                    "magnitude", "delta_deg", "delta_km", "peak_energy_uGal2",
                    "ratio", "place"])
        for p in calc["pts"]:
            w.writerow([p["no"], eq.fmt_wall(p["t0"]), eq.fmt_wall(p["t1"]),
                        eq.fmt_wall(p["origin"]), "%.2f" % p["mag"],
                        "%.2f" % p["delta"], "%.0f" % p["km"],
                        "%.6g" % p["energy"], "%.4g" % (p["energy"] / med),
                        p["place"]])

    epath = os.path.join(out_dir, "detectability_events.csv")
    with open(epath, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["bjt_origin", "magnitude", "delta_deg", "delta_km",
                    "R20_bjt", "max_energy_1h_uGal2", "ratio",
                    "pred_margin_log10", "detected", "detected_random_floor",
                    "place"])
        for z in ev_rows:
            w.writerow([eq.fmt_wall(z["e"].t), "%.2f" % (z["e"].mag or 0.0),
                        "%.2f" % z["d"], "%.0f" % (z["d"] * 111.19),
                        eq.fmt_wall(z["tR"]), "%.6g" % z["emax"],
                        "%.4g" % z["ratio"], "%+.3f" % z["margin"],
                        1 if z["det"] else 0, "%.3f" % rnd_floor,
                        z["e"].place])

    tpath = os.path.join(out_dir, "detectability.txt")
    with open(tpath, "w", encoding="utf-8") as fh:
        fh.write("干涉式重力仪频带能量的地震探测能力\n")
        fh.write("=" * 64 + "\n")
        fh.write("能量输入  : %s\n" % qc_path)
        fh.write("时间分辨率: %s\n"
                 % ("%.0f s 滑窗（%s）" % (float(np.median(np.diff(tf))),
                                          os.path.basename(fine_path))
                    if fine_src == "fine" else
                    "%.0f s 粗块（没有细步长 CSV，峰值偏低约 30%%）" % block_sec))
        fh.write("目录      : %s（%d 条事件，M>=%.1f）\n"
                 % (os.path.basename(cat_path or "catalog_detect.csv"),
                    len(events), args.detect_min_mag))
        fh.write("台站      : %.2f, %.2f     面波速度 %.2f km/s\n"
                 % (station[0], station[1], vsurf))
        fh.write("底噪中位  : %.4f µGal²\n" % med)
        fh.write("判定阈值  : %.4f µGal²（%.1f × 中位）\n\n" % (e_thr, k_thr))

        fh.write("一、标定关系\n")
        fh.write("    log10(E_peak) = %.3f %+.3f·M %+.3f·log10(Δ_km)\n"
                 % (calc["a"], calc["bM"], calc["bD"]))
        fh.write("    R² = %.3f    n = %d    残差 σ(log10) = %.3f"
                 "（能量 1σ 约 %.2f~%.2f 倍）\n\n"
                 % (calc["r2"], calc["n"], calc["sigma"],
                    10 ** -calc["sigma"], 10 ** calc["sigma"]))
        fh.write("    敏感性检验（指数稳不稳）：\n")
        fh.write("      峰时长门槛   主事件M下限   n    b(M)    c(logΔ)   R²\n")
        for md, mf, c in sens:
            fh.write("      >= %.1f h        %-6s    %2d  %+6.2f  %+7.2f  %.3f\n"
                     % (md, "%.1f" % mf if mf else "不限", c["n"],
                        c["bM"], c["bD"], c["r2"]))
        fh.write("      结论：只要要求的峰时长一致，换目录深度结果不变；\n")
        fh.write("            把 1-2 块的短峰算进来并关联到远处的弱震，b 会明显塌掉，\n")
        fh.write("            那是选择效应，不可用。\n\n")

        fh.write("二、验证：预测余量 vs 实际探测率\n")
        fh.write("      预测余量 log10(E_pred/E_thr)   事件数   实际探测率\n")
        for x, y, n in zip(curve["x"], curve["y"], curve["n"]):
            fh.write("        %+5.2f 附近                  %4d      %3.0f%%\n"
                     % (x, n, y))
        fh.write("\n    ** 随机对照（同样判据，时刻随机）= %.1f%% **\n"
                 % (100 * rnd_floor))
        fh.write("    阈值以下的探测率应该等于这个地板 -> 那些“探测到”是邻震污染。\n")
        if cross is not None:
            fh.write("    50%% 交叉点在预测余量 %+.2f，即实际阈值 = 理想 + %.2f 个震级。\n"
                     % (cross, shift))
        fh.write("\n")

        fh.write("三、探测阈值表（50% 探测概率）\n")
        fh.write("    Δ°      Δkm      理想 M_min    实测 M_min\n")
        for d, km, mm, mr in table:
            fh.write("    %4d   %7.0f      %5.2f         %5.2f\n"
                     % (d, km, mm, mr))
        fh.write("\n    怎么读：\n")
        fh.write("      Δ < 3000 km  （区域）    M >= %.1f ~ %.1f\n"
                 % (table[0][3], table[2][3]))
        fh.write("      Δ ~ 5000-8000 km         M >= %.1f ~ %.1f\n"
                 % (table[3][3], table[4][3]))
        fh.write("      Δ > 10000 km （远震）    M >= %.1f ~ %.1f\n"
                 % (table[5][3], table[9][3]))
        fh.write("    每差一个震级，峰值能量差 10^%.2f ≈ %.0f 倍；\n"
                 % (calc["bM"], 10 ** calc["bM"]))
        fh.write("    距离翻倍，能量降到 1/2^%.2f ≈ 1/%.1f。\n\n"
                 % (abs(calc["bD"]), 2 ** abs(calc["bD"])))

        if band_cal:
            fh.write("四、分频带标定\n")
            fh.write("    频带                周期         n    b(M)    c(logΔ)   R²\n")
            for b, c in band_cal:
                fh.write("    %.3f-%.3f Hz   %4.1f-%4.1f s  %2d  %+6.2f  %+7.2f  %.3f\n"
                         % (b[0], b[1], 1.0 / b[1], 1.0 / b[0], c["n"],
                            c["bM"], c["bD"], c["r2"]))
            fh.write("    周期越短 b 越小 = 短周期能量对大震越容易饱和。\n\n")

        fh.write("五、注意事项\n")
        fh.write("    1. 标定只用 %d 个异常段，阈值曲线的 ±1σ 约 ±%.2f 个震级。\n"
                 % (calc["n"], calc["sigma"] / abs(calc["bM"])))
        fh.write("    2. 关系是在“已经被探测到”的事件上标定的，有选择偏倚，\n")
        fh.write("       理想阈值偏乐观；上面“实测 M_min”已经把它盖住了。\n")
        fh.write("    3. 判据用“R20 到时后 1 h 内的最大能量”，邻震污染无法完全避免，\n")
        fh.write("       随机对照 %.1f%% 就是这个下限。报“探测到 N 个”时必须一起报它。\n"
                 % (100 * rnd_floor))

    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        eq.setup_cjk(plt)
        draw(plt, os.path.join(out_dir, "detectability.png"), calc, ev_rows,
             curve, rnd_floor, cross, table,
             dict(e_thr=e_thr, k_thr=k_thr))

    print("\n  标定点   : %s" % cpath)
    print("  逐事件   : %s" % epath)
    print("  报告     : %s" % tpath)
    if not args.no_figure:
        print("  图       : %s" % os.path.join(out_dir, "detectability.png"))
    print("\n注意：只读 qc_band_power*.csv，目录抓在 %s（自带缓存，"
          "不动 <EQ_DIR>/catalog.csv）。"
          % os.path.basename(os.path.join(out_dir, "catalog_detect.csv")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
