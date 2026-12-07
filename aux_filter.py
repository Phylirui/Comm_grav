#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass


import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib import aux_lowpass
from dataloader import parse_time_tokens


def read_raw(path):
    comments, body = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.rstrip("\n")
            if not s.strip():
                continue
            (comments if s.lstrip().startswith("#") else body).append(s)
    return comments, body


def split_body(body):
    head, nums = [], []
    ntime = None
    for s in body:
        f = s.split()
        _val, used, _txt = parse_time_tokens(f)
        if used == 0:
            sys.exit("[错误] 这一行的时间认不出来（TIME_FORMAT 对不上？）:\n  %s"
                     % s[:80])
        if ntime is None:
            ntime = used
        elif used != ntime:
            sys.exit("[错误] 时间列数不一致（前面 %d 个 token，这行 %d 个）:\n  %s"
                     % (ntime, used, s[:80]))
        head.append(f[:used])
        nums.append([float(x) for x in f[used:]])
    if not nums:
        sys.exit("[错误] 没有数据行")
    return head, np.array(nums, float), (ntime or 1)


I_SIG_COL = 0


def filter_file(src, dst, cutoff, order=4, verbose=True):
    if not os.path.exists(src):
        sys.exit("[错误] 找不到 %s" % src)
    comments, body = read_raw(src)
    if not body:
        sys.exit("[错误] %s 里没有数据行" % src)
    head, M, ntime = split_body(body)
    if M.shape[1] < 5:
        sys.exit("[错误] %s 只有 %d 个数值列，没有环境道（第 5 列起）"
                 % (src, M.shape[1]))
    off = I_SIG_COL
    stamp = np.array([parse_time_tokens(h)[0] for h in head], float)
    dt = np.diff(stamp)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if not dt.size:
        sys.exit("[错误] 时间列算不出采样率（是不是没排序 / 有重复？）")
    fs = 1.0 / float(np.median(dt))
    if not (1e-5 <= fs <= 100.0):
        sys.exit(
            "[错误] 算出来的采样率是 %.4g Hz，明显不对（应在 1e-5 ~ 100 Hz）。\n"
            "  时间占 %d 个 token，首行时间字段 %r，中位间隔 %.6g s\n"
            "  多半是时间列被认成了别的列。" % (fs, ntime,
                                            " ".join(head[0]) if head else "",
                                            1.0 / fs if fs else 0.0))
    print("           采样率   : %.6g Hz（中位间隔 %.1f s，时间占 %d 个 token）"
          % (fs, 1.0 / fs, ntime))
    cut_eff = float(cutoff or 0.0)
    if cut_eff >= 0.5 * fs:
        sys.exit("[错误] 截止 %.4g Hz 超过了 Nyquist %.4g Hz" % (cut_eff, 0.5*fs))
    aux = M[:, off + 3:]
    if verbose:
        print("读入     : %s" % src)
        print("           %d 行，%d 个环境道，fs = %.4g Hz"
              % (M.shape[0], aux.shape[1], fs))
        if cut_eff > 0:
            print("低通     : 截止 %.6g Hz（周期 %.2f h），%d 阶 Butterworth，"
                  "零相位 filtfilt" % (cut_eff, 1.0 / cut_eff / 3600.0, order))
    if cut_eff <= 0:
        if verbose:
            print("低通     : 关闭（截止 0）-> 环境道原样拷贝一份")
        af = aux
    else:
        af = aux_lowpass(aux, fs, cutoff_hz=cut_eff, order=order)
        if af is aux:
            sys.exit("[错误] 低通没生效（截止 %.4g Hz 对 fs=%.4g Hz 不合适）"
                     % (cut_eff, fs))

    if verbose and cut_eff > 0:
        for j in range(aux.shape[1]):
            r = af[:, j].std() / (aux[:, j].std() or 1.0)
            print("  道 %-2d : std %.6g -> %.6g  （保留 %.1f%%）"
                  % (j + 1, aux[:, j].std(), af[:, j].std(), 100 * r))

    Mf = M.copy()
    Mf[:, off + 3:] = af
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        for c in comments:
            fh.write(c + "\n")
        if cut_eff > 0:
            fh.write("# ==== 环境道已低通到 %.6g Hz（周期 %.2f h）====\n"
                     % (cut_eff, 1.0 / cut_eff / 3600.0))
        else:
            fh.write("# ==== 环境道低通关闭（截止 0），本文件是原样拷贝 ====\n")
        fh.write("# 源文件: %s\n" % os.path.basename(src))
        for i, h in enumerate(head):
            fh.write("%s %s\n" % (" ".join(h),
                                  " ".join("%.10g" % v for v in Mf[i])))
    if verbose:
        print("写出     : %s" % dst)
    return dst


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    pc = None
    try:
        import pipeline_config as pc
        d_data = os.path.join(pc.DATA_DIR, "data_%ds.txt" % pc.PRIMARY_INTERVAL)
        d_out = os.path.join(pc.DATA_DIR,
                             "data_%ds_filter.txt" % pc.PRIMARY_INTERVAL)
    except Exception:
        d_data = os.path.join(root, "data", "data_100s.txt")
        d_out = os.path.join(root, "data", "data_100s_filter.txt")
    d_cut = float(getattr(pc, "ASD_AUX_LOWPASS_HZ", 0.0) or 0.0) or 1e-4

    ap = argparse.ArgumentParser(
        description="环境道低通，产出 data_100s_filter.txt（只给 ASD 用）")
    ap.add_argument("--data", default=d_data, help="输入的 data_100s.txt")
    ap.add_argument("--out", default=d_out, help="输出文件名")
    ap.add_argument("--cutoff", type=float, default=d_cut,
                    help="低通截止 Hz。默认取 pipeline_config.ASD_AUX_LOWPASS_HZ，"
                         "为 0 时用 %.4g（周期 %.2f h）"
                         % (d_cut, 1.0 / d_cut / 3600.0))
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)

    print("=" * 72)
    print("环境道低通（给下游准备一份数据；截止 0 时原样拷贝）")
    print("=" * 72)
    filter_file(a.data, a.out, a.cutoff, a.order, verbose=not a.quiet)
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
