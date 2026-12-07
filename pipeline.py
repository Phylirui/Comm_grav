#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_config as cfg
from dataloader import load_dataset, interval_tag, tagged

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

ROOT = cfg.ROOT
PY = sys.executable


def run(title, argv, cwd=None):
    cfg.banner(title)
    print("  命令: %s\n" % " ".join('"%s"' % a if " " in a else a
                                   for a in argv))
    proc = subprocess.run(argv, cwd=cwd or ROOT)
    if proc.returncode != 0:
        sys.exit("\n[失败] %s 返回码 %d" % (title, proc.returncode))
    return proc.returncode


STAGE_SCRIPTS = {
    "ave_laser.py": ["--data-dir", "--out-dir", "--windows", "--rebuild"],
    "merge_average.py": ["--out-dir", "--intervals", "--start-time",
                         "--anchor-file"],
    "build_dataset.py": ["--work-dir", "--data-dir", "--intervals"],
    "fill_tide.py": ["--auto", "--tide-dir"],
    "calib.py": ["--data", "--out"],
    "tide_correlation.py": ["--data", "--curve", "--out", "--aux-lp",
                            "--allan", "--allan-dir", "--only-allan",
                            "--drop"],
    "laser_to_displacement.py": ["--coeff", "--laser", "--out", "--block-sec"],
    "asd_new.py": ["--x3", "--block", "--average", "--coeff", "--curve",
                   "--out-rate", "--match-overlap", "--no-splice",
                   "--exclude-file", "--exclude-margin", "--aux-filter"],
    "qc_raw_a.py": ["--source", "--band", "--threshold", "--catalog",
                    "--drill", "--rate-in", "--block", "--out-rate",
                    "--min-duration", "--psd-step", "--fine-bands"],
    "eqcatalog.py": ["--mag-col", "--before", "--after", "--min-mag"],
    "psd_check.py": ["--laser", "--nperseg", "--hours", "--coeff"],
    "plot_compare.py": ["--data", "--tide-col", "--grav-col", "--bin-sec",
                        "--tag"],
    "aux_filter.py": ["--data", "--out", "--cutoff", "--order"],
    "eqcatalog_global.py": ["--min-mag", "--sources", "--cache", "--offline",
                            "--refresh", "--out"],
    "seismo_tt.py": [],
    "detectability.py": ["--qc", "--fine", "--out", "--catalog", "--station",
                         "--vsurf", "--bands", "--threshold",
                         "--min-duration-h", "--min-mag", "--n-random",
                         "--seed", "--no-figure"],
    "earthquake_decay.py": ["--qc", "--psd", "--out", "--catalog",
                            "--peak-table", "--station", "--bands",
                            "--band-tmax",
                            "--threshold", "--min-duration-h", "--pre-hours",
                            "--post-hours", "--max-peaks", "--min-r2",
                            "--min-ntau"],
    "earthquake_study.py": ["--data", "--out", "--qc", "--psd", "--station",
                            "--min-mag", "--threshold", "--min-duration-h",
                            "--span-source", "--max-peaks", "--plot-bins",
                            "--list-only", "--offline"],
}


def script_paths():
    return {name: os.path.join(cfg.SCRIPT_DIR, name)
            for name in STAGE_SCRIPTS}


def probe_script(path, flags):
    if not os.path.exists(path):
        return "文件不存在：%s" % path
    try:
        proc = subprocess.run([PY, path, "--help"],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=60)
        text = proc.stdout.decode("utf-8", errors="replace")
    except Exception as exc:
        return "无法运行 %s --help：%s" % (os.path.basename(path), exc)
    missing = [f for f in flags if f not in text]
    if not missing:
        return None
    looks_like_help = ("--help" in text) and ("usage" in text.lower())
    if proc.returncode == 0 and looks_like_help:
        return ("旧版本，不认这些参数：%s\n"
                "        这个文件是 %s，请用新版覆盖它"
                % (", ".join(missing), path))
    tail = [ln for ln in text.strip().splitlines() if ln.strip()][-14:]
    if not tail:
        tail = ["（什么都没有输出）"]
    return ("跑不起来（退出码 %d），不是版本旧这么简单。\n"
            "        自己在项目根目录跑一下这条看完整报错：\n"
            "            python script\\%s --help\n"
            "        --help 的实际输出（末尾 14 行）：\n%s"
            % (proc.returncode, os.path.basename(path),
               "\n".join("          | " + ln for ln in tail)))


def preflight(only=None):
    problems = []
    for name, path in script_paths().items():
        if only and name not in only:
            continue
        err = probe_script(path, STAGE_SCRIPTS[name])
        if err:
            problems.append((name, err))
    return problems


REQUIRED_CONFIG = [
    ("REG_AUX_LOWPASS_HZ", "回归链环境道低通截止 (Hz)"),
    ("ASD_AUX_LOWPASS_HZ", "ASD 低频支路环境道低通截止 (Hz)"),
    ("ALLAN_DIR", "Allan 输出目录"),
    ("ASD_DIR", "ASD 输出目录"),
    ("QC_BAND", "体检判据频带 (Hz)"),
    ("QC_THRESHOLD", "体检异常阈值倍数"),
    ("QC_MIN_DURATION_H", "体检保留的最短异常时长 (h)"),
    ("QC_BLOCK_SEC", "体检每块多少秒"),
    ("EQ_DIR", "地震研究输出目录"),
    ("EQ_STATION", "地震研究用的台站 (纬度, 经度)"),
    ("EQ_MIN_MAG", "地震研究抓目录的震级下限"),
    ("EQ_BEFORE_SEC", "事件窗往前留多少秒"),
    ("EQ_CODA_SEC", "事件窗尾波留多少秒"),
    ("EQ_CATALOG_CACHE", "目录缓存文件名"),
    ("EQ_ASD_SUBDIR", "逐峰值 ASD 图的子目录名"),
    ("EQ_TIME_DIR", "能量衰减拟合的输出目录"),
    ("EQ_DETECT_DIR", "探测能力分析的输出目录"),
    ("EQ_DETECT_NRAND", "探测能力分析的随机对照采样次数"),
    ("EQ_DETECT_MIN_MAG", "探测能力分析自己抓的目录震级下限"),
    ("EQ_DECAY_PRE_SEC", "衰减截取：峰值前留多少秒"),
    ("EQ_DECAY_POST_SEC", "衰减截取：峰值后留多少秒"),
]


def cfg_source_count(name):
    try:
        src = open(cfg.__file__, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        return 0
    return len(re.findall(r"^%s\s*=" % re.escape(name), src, re.M))


def cfgval(name, default=None):
    if hasattr(cfg, name):
        n = cfg_source_count(name)
        if n > 1:
            sys.exit(
                "[错误] %s 在 %s 里被赋值了 %d 次（重复定义）。\n"
                "  Python 只认最后一个，所以你改前面那处不起作用。\n"
                "  请把重复的那几行删掉，只留一行。"
                % (name, cfg.__file__, n))
        return getattr(cfg, name)
    missing = [n for n, _ in REQUIRED_CONFIG if not hasattr(cfg, n)]
    sys.exit(
        "[错误] pipeline_config.py 里缺少这些配置项：\n    %s\n"
        "  说明：%s\n\n"
        "  你的 script/pipeline_config.py 是旧版。请用新版覆盖它，"
        "否则低通等参数\n  会被当成 0（看起来就是\"参数没用上\"）。\n"
        "  需要的项：\n%s"
        % ("\n    ".join(missing),
           dict(REQUIRED_CONFIG).get(name, ""),
           "\n".join("    %-22s %s" % (n, d) for n, d in REQUIRED_CONFIG)))


def check_config_keys(quiet=False):
    missing = [n for n, _ in REQUIRED_CONFIG if not hasattr(cfg, n)]
    if missing and not quiet:
        print("[警告] pipeline_config.py 缺少：%s" % ", ".join(missing))
        print("       这些功能会静默失效（低通参数会被当成 0）。"
              "请用新版覆盖 pipeline_config.py。")
    return missing


def require(names):
    problems = preflight(only=set(names))
    if not problems:
        return
    print("\n" + "!" * 72)
    print("脚本版本不对，先别跑：")
    for name, err in problems:
        print("  * %s" % name)
        print("      %s" % err)
    print("\n  这些 .py 要和项目里其它文件一起拷贝，不能只拷一部分。")
    print("  检查：python pipeline.py check")
    print("!" * 72)
    sys.exit(3)


def stage_check():
    check_config_keys()
    cfg.banner("脚本版本检查")
    print("Python : %s" % PY)
    print("项目根 : %s\n" % ROOT)
    bad = 0
    for name, path in script_paths().items():
        err = probe_script(path, STAGE_SCRIPTS[name])
        if err is None:
            print("  [OK]   %-22s %s" % (name, path))
        else:
            bad += 1
            print("  [旧]   %-22s %s" % (name, path))
            print("         %s" % err)
    print("")
    if bad:
        print("%d 个脚本需要更新（把项目里同名文件重新拷过去即可）。" % bad)
        return 1
    print("全部脚本都是新版，可以跑。")
    return 0


def ask_stage():
    print("")
    print("=" * 62)
    print("  重力仪数据处理流程")
    print("=" * 62)
    print("  [1] all          全流程 = 2 Build + 3 Regress + 4 Allan + 5 ASD")
    print("                     （不含 6 displacement / 9 earthquake，要单独跑）")
    print("  [2] build        拼数据：laser/ + Regress_Data/ -> data/data_100s.txt、data_10s.txt")
    print("  [3] regress      回归 + 潮汐对比：")
    print("                     aux_filter -> data_<tag>_tide_filter.txt")
    print("                     calib.py   -> f(x) 曲线 + 系数")
    print("                     tide_correlation.py -> 潮汐回归 + 图")
    print("                     plot_compare.py     -> 逐小时对比（只做 100 s）")
    print("  [4] allan        Allan 方差（只做 10 s）")
    print("                     输出到 %s" % _rel(getattr(cfg, "ALLAN_DIR", "")))
    print("  [5] asd          体检 + 幅度谱密度")
    print("                     qc_raw_a.py -> qc_exclude.txt")
    print("                     asd_new.py  -> ASD（拼接 + 传递函数修正）")
    print("                     输出到 %s" % _rel(getattr(cfg, "ASD_DIR", "")))
    print("  [6] displacement 激光信号 -> 20 Hz 位移，每 500 s 一个文件")
    print("                     （用 10 s 标定的 f(x)；不在 all 里，要单独跑）")
    print("  [7] status       只看当前状态")
    print("  [8] check        检查各阶段脚本是不是新版")
    print("  [9] earthquake   频带异常 × 地震目录：")
    print("                     eqcatalog_global.py 抓 USGS + CENC 目录")
    print("                     earthquake_study.py 对照异常峰值，逐条地震出 ASD")
    print("                     输出到 %s" % _rel(getattr(cfg, "EQ_DIR", "")))
    print("                     （只读 qc_band_power.csv，不动 qc_exclude.txt）")
    print("  [0] exit         退出")
    print("")
    try:
        choice = input("请选择 [1/2/3/4/5/6/7/8/9/0] (回车默认 1，q 退出): "
                       ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "quit"
    if choice in ("q", "quit", "exit", "0"):
        return "quit"
    return {"2": "build", "3": "regress", "4": "allan", "5": "asd",
            "6": "displacement", "7": "status",
            "8": "check", "9": "earthquake"}.get(choice, "all")


def _rel(path):
    if not path:
        return "?"
    root = os.path.dirname(cfg.SCRIPT_DIR)
    try:
        r = os.path.relpath(str(path), root)
    except ValueError:
        return str(path)
    return r if not r.startswith("..") else str(path)


def read_anchor():
    path = os.path.join(cfg.WORK_DIR, "laser_anchor.txt")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return fh.readline().strip()


def tide_state():
    path = os.path.join(cfg.DATA_DIR, "data_%ds.txt" % cfg.PRIMARY_INTERVAL)
    if not os.path.exists(path):
        return path, 0, 0, False
    ds = load_dataset(path)
    return path, ds.get("tide_filled", 0), ds["n"], True


def stage_build():
    cfg.ensure_dirs(cfg.WORK_DIR, cfg.DATA_DIR)
    require(["ave_laser.py", "merge_average.py", "build_dataset.py",
             "fill_tide.py"])

    run("步骤 1/3  ave_laser.py：100 Hz 激光 -> 10 s / 100 s 平均表",
        [PY, os.path.join(cfg.SCRIPT_DIR, "ave_laser.py"),
         "--data-dir", cfg.LASER_DIR,
         "--out-dir", cfg.WORK_DIR,
         "--windows"] + [str(int(v)) for v in cfg.INTERVALS] +
        (["--year", str(cfg.YEAR)] if cfg.YEAR else []))

    anchor = read_anchor()
    if anchor:
        print("\n网格锚点（laser 第一条记录）: %s" % anchor)

    folders = [os.path.join(cfg.REGRESS_DIR, name)
               for name, _cols in cfg.AUX_SOURCES]
    folders = [f for f in folders if os.path.isdir(f)]
    if not folders:
        sys.exit("[错误] %s 下没有找到 %s 子文件夹"
                 % (cfg.REGRESS_DIR,
                    "/".join(n for n, _ in cfg.AUX_SOURCES)))

    argv = [PY, os.path.join(cfg.SCRIPT_DIR, "merge_average.py")] + folders + [
        "--out-dir", cfg.WORK_DIR,
        "--intervals"] + [str(v) for v in cfg.INTERVALS] + [
        "--start-time", "auto",
        "--anchor-file", os.path.join(cfg.WORK_DIR, "laser_anchor.txt")]
    if cfg.YEAR:
        argv += ["--year", str(cfg.YEAR)]
    run("步骤 2/3  merge_average.py：环境道 -> 10 s / 100 s 网格", argv)

    bargv = [PY, os.path.join(cfg.SCRIPT_DIR, "build_dataset.py"),
             "--work-dir", cfg.WORK_DIR,
             "--data-dir", cfg.DATA_DIR,
             "--intervals"] + [str(v) for v in cfg.INTERVALS]
    if getattr(cfg, "BUILD_ALLOW_SHRINK", False):
        bargv += ["--force"]
    run("步骤 3/4  build_dataset.py：拼装 data_100s.txt / data_10s.txt", bargv)

    import fill_tide
    targets = [os.path.join(cfg.DATA_DIR, "data_%ds.txt" % int(v))
               for v in sorted(cfg.INTERVALS)]
    if getattr(cfg, "TIDE_AUTO_FILL", True):
        cfg.banner("步骤 4/4  fill_tide.py：从 Theory_tide/ 自动填理论潮汐")
        stats = fill_tide.auto_fill(targets, cfg.TIDE_DIR)
        missing = [p for p, (f, _n) in stats.items() if f == 0]
        if missing:
            print("\n[注意] 这些文件没填上 tide（Theory_tide/ 里可能没有"
                  "覆盖该时段的文件）：")
            for p in missing:
                print("  %s" % p)
    else:
        print("\n[跳过] TIDE_AUTO_FILL = False，tide 需自行填写")

    path, filled, total, ok = tide_state()
    if ok and filled < total:
        print("\n" + "=" * 72)
        print("下一步：data_100s.txt 的 tide 列还差 %d/%d 行没填。" % (total - filled, total))
        print("  填法二选一：")
        print("    1) 直接编辑 %s 的第 3 列" % path)
        print("    2) 把理论潮汐放进 %s 后重跑本脚本" % cfg.TIDE_DIR)
        print("  填完再跑一次 python pipeline.py regress 即可。")
        print("=" * 72)


def stage_regress():
    cfg.ensure_dirs(cfg.OUT_DIR)
    require(["calib.py", "tide_correlation.py", "fill_tide.py",
             "aux_filter.py", "plot_compare.py"])

    intervals = sorted(float(v) for v in cfg.INTERVALS)
    targets = [os.path.join(cfg.DATA_DIR, "data_%ds.txt" % int(v))
               for v in intervals]
    targets = [q for q in targets if os.path.exists(q)]
    if not targets:
        sys.exit("[错误] %s 下没有 data_<间隔>s.txt，先跑 "
                 "python pipeline.py build" % cfg.DATA_DIR)

    if getattr(cfg, "TIDE_AUTO_FILL", True):
        import fill_tide
        need = []
        for q in targets:
            ds = load_dataset(q)
            if ds.get("tide_filled", 0) == 0:
                need.append(q)
        if need:
            cfg.banner("tide 为空，先尝试从 Theory_tide/ 自动填")
            fill_tide.auto_fill(need, cfg.TIDE_DIR)

    usable = []
    for q in targets:
        ds = load_dataset(q)
        if not ds["tide_ok"]:
            print("[跳过] %s 的 tide 列是空的" % q)
            continue
        if ds.get("tide_filled", 0) < ds["n"]:
            print("[提示] %s 的 tide 填了 %d/%d 行，其余含 nan 的行会被丢掉"
                  % (q, ds["tide_filled"], ds["n"]))
        usable.append(q)
    if not usable:
        sys.exit("[错误] 没有可用的 tide。请把理论潮汐（nm/s^2）放进 %s，\n"
                 "  文件名形如 NanJing_100s_2026_10_06_002000_150.csv。"
                 % cfg.TIDE_DIR)

    lp = float(cfgval("REG_AUX_LOWPASS_HZ") or 0.0)
    cfg.banner("环境道低通：REG_AUX_LOWPASS_HZ = %.6g Hz%s"
               % (lp, "（关闭，原样拷贝）" if lp <= 0 else "")
               + "\n  配置文件 : %s" % cfg.__file__)
    _tmp = []
    for q in usable:
        dst = q.replace(".txt", "_tide_filter.txt")
        argv = [PY, os.path.join(cfg.SCRIPT_DIR, "aux_filter.py"),
                "--data", q, "--out", dst, "--cutoff", str(lp)]
        if lp <= 0:
            argv.append("-q")
        run("aux_filter.py：%s -> %s" % (os.path.basename(q),
                                        os.path.basename(dst)), argv)
        _tmp.append(dst)
    usable = _tmp

    made = []
    for q in usable:
        tag = interval_tag(q)
        tagtxt = tag or "(无间隔标记)"
        run("calib.py [%s]：光强-位移曲线 f(x) + 漂移 + 环境道" % tagtxt,
            [PY, os.path.join(cfg.SCRIPT_DIR, "calib.py"),
             "--data", q, "--out", cfg.OUT_DIR, "--aux-lp", "0"])
        curve = tagged(cfg.OUT_DIR, "calib_curve", tag, "csv")
        if not os.path.exists(curve):
            sys.exit("[错误] 没有生成 %s" % curve)

        argv = [PY, os.path.join(cfg.SCRIPT_DIR, "tide_correlation.py"),
                "--data", q, "--curve", curve, "--out", cfg.OUT_DIR,
                "--aux-lp", "0"]
        run("tide_correlation.py [%s]：潮汐回归 + 图 + 导出模型" % tagtxt,
            argv)
        made.append((tag, False))

    print("\n" + "=" * 72)
    print("全部完成，结果在 %s ：" % cfg.OUT_DIR)
    for tag, _ in made:
        print("  [%s]" % (tag or "无标记"))
        for base in ("calib_curve", "calib_coefficients", "calib_x",
                     "calib_summary", "calib_fig", "figdata_calib",
                     "regress_model", "tide_series_ugal",
                     "fig_theory_vs_experiment",
                     "figdata_theory_vs_experiment",
                     "fig_hourly_compare", "hourly_mean"):
            for ext in ("csv", "json", "txt", "png"):
                q = tagged(cfg.OUT_DIR, base, tag, ext)
                if os.path.exists(q):
                    print("     %s %s" % ("[√]", os.path.basename(q)))
    print("=" * 72)

    stage_compare()


def stage_allan():
    cfg.ensure_dirs(getattr(cfg, "ALLAN_DIR", cfg.OUT_DIR))
    require(["tide_correlation.py", "aux_filter.py"])
    adir = getattr(cfg, "ALLAN_DIR", cfg.OUT_DIR)

    tags = [int(float(v)) for v in getattr(cfg, "ALLAN_INTERVALS", [])]
    if not tags:
        print("[跳过] ALLAN_INTERVALS 是空的，没有间隔要算 Allan")
        return
    print("Allan 间隔 : %s   输出目录 : %s"
          % (", ".join("%ds" % v for v in tags), adir))

    made = []
    for v in tags:
        data = os.path.join(cfg.DATA_DIR, "data_%ds_tide_filter.txt" % v)
        if not os.path.exists(data):
            print("[跳过] 缺少 %s（先跑 regress）" % data)
            continue
        curve = tagged(cfg.OUT_DIR, "calib_curve", "%ds" % v, "csv")
        if not os.path.exists(curve):
            print("[跳过] 缺少 %s（先跑 regress）" % curve)
            continue
        run("tide_correlation.py [%ds]：Allan 方差" % v,
            [PY, os.path.join(cfg.SCRIPT_DIR, "tide_correlation.py"),
             "--data", data, "--curve", curve,
             "--out", cfg.OUT_DIR, "--aux-lp", "0",
             "--allan", "--allan-dir", adir, "--only-allan"])
        made.append(v)

    print("\n" + "=" * 72)
    print("Allan 完成，结果在 %s ：" % adir)
    for v in made:
        for base, ext in (("fig_allan", "png"), ("allan", "csv"),
                          ("figdata_allan", "csv")):
            q = tagged(adir, base, "%ds" % v, ext)
            print("   %s %s" % ("[√]" if os.path.exists(q) else "[ ]",
                                os.path.basename(q)))
    print("=" * 72)


def stage_displacement():
    require(["laser_to_displacement.py"])
    interval = int(getattr(cfg, "DISPLACEMENT_CALIB_INTERVAL", 10))
    coeff = tagged(cfg.OUT_DIR, "calib_coefficients", "%ds" % interval, "json")
    curve = tagged(cfg.OUT_DIR, "calib_curve", "%ds" % interval, "csv")
    if not os.path.exists(coeff):
        sys.exit("[错误] 找不到 %s\n"
                 "  位移换算要用回归得到的 f(x)，先跑一次：\n"
                 "    python script/pipeline.py regress" % coeff)
    cfg.ensure_dirs(getattr(cfg, "DISPLACEMENT_DIR",
                            os.path.join(cfg.ROOT, "displacement")))
    argv = [PY, os.path.join(cfg.SCRIPT_DIR, "laser_to_displacement.py"),
            "--laser", cfg.LASER_DIR,
            "--out", getattr(cfg, "DISPLACEMENT_DIR",
                             os.path.join(cfg.ROOT, "displacement")),
            "--coeff", coeff,
            "--rate", str(getattr(cfg, "DISPLACEMENT_RATE_HZ", 20.0)),
            "--block-sec", str(getattr(cfg, "DISPLACEMENT_BLOCK_SEC", 500.0))]
    if os.path.exists(curve):
        argv += ["--curve", curve]
    if cfg.YEAR:
        argv += ["--year", str(cfg.YEAR)]
    run("laser_to_displacement.py：激光信号 -> %g Hz 位移，每 %g s 一个文件"
        % (getattr(cfg, "DISPLACEMENT_RATE_HZ", 20.0),
           getattr(cfg, "DISPLACEMENT_BLOCK_SEC", 500.0)), argv)


def stage_asd():
    require(["qc_raw_a.py", "asd_new.py", "laser_to_displacement.py",
             "aux_filter.py"])
    adir = getattr(cfg, "ASD_DIR", cfg.OUT_DIR)
    cfg.ensure_dirs(adir)

    interval = int(getattr(cfg, "PRIMARY_INTERVAL", 100))
    cal_iv = int(getattr(cfg, "DISPLACEMENT_CALIB_INTERVAL", 10))
    x3 = tagged(cfg.OUT_DIR, "data_x3_corrected", "%ds" % interval, "txt")
    coeff = tagged(cfg.OUT_DIR, "calib_coefficients", "%ds" % cal_iv, "json")
    curve = tagged(cfg.OUT_DIR, "calib_curve", "%ds" % cal_iv, "csv")
    missing = [q for q in (x3, coeff, curve) if not os.path.exists(q)]
    if missing:
        sys.exit("[错误] 缺少：\n  %s\n"
                 "  ASD 要用回归输出，先跑一次：\n"
                 "    run_pipeline.bat regress" % "\n  ".join(missing))

    print("ASD 输出目录 : %s" % adir)

    qc_argv = [PY, os.path.join(cfg.SCRIPT_DIR, "qc_raw_a.py"),
               "--source", "laser",
               "--laser", cfg.LASER_DIR,
               "--coeff", coeff,
               "--curve", curve,
               "--out", adir]
    if cfg.YEAR:
        qc_argv += ["--year", str(cfg.YEAR)]
    _fstep = float(getattr(cfg, "QC_PSD_STEP", 0.0) or 0.0)
    if _fstep > 0:
        qc_argv += ["--psd-step", "%g" % _fstep]
        _fb = getattr(cfg, "QC_FINE_BANDS", ()) or ()
        if _fb:
            qc_argv += ["--fine-bands",
                        " ".join("%.4f-%.4f" % (b[0], b[1]) for b in _fb)]
        print("   [注意] QC_PSD_STEP=%g：会额外写 qc_band_power_fine.csv"
              % _fstep)
    run("qc_raw_a.py：数据体检（逐块算频带能量，合并 + 按时长筛选后"
        "写 qc_exclude.txt）", qc_argv)

    excl = os.path.join(adir, "qc_exclude.txt")
    if os.path.exists(excl):
        n = 0
        with open(excl, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#") and "," in line:
                    n += 1
        print("\n[衔接] %s 里有 %d 段要剔除，交给 asd_new.py\n"
              % (os.path.basename(excl), n))
    else:
        print("\n[衔接] 体检没有产出 qc_exclude.txt，ASD 不做剔除\n")

    argv = [PY, os.path.join(cfg.SCRIPT_DIR, "asd_new.py"),
            "--x3", x3,
            "--laser", cfg.LASER_DIR,
            "--coeff", coeff,
            "--curve", curve,
            "--out", adir,
            "--block", str(getattr(cfg, "ASD_SEG_SEC_B", 400.0)),
            "--aux-filter", str(cfgval("ASD_AUX_LOWPASS_HZ") or 0.0),
            "--nominal-f0", str(getattr(cfg, "ASD_NOMINAL_F0", 1.8)),
            "--fit-half-width", str(getattr(cfg, "ASD_FIT_HALF_WIDTH", 0.35))]
    if os.path.exists(excl):
        argv += ["--exclude-file", excl]
    if cfg.YEAR:
        argv += ["--year", str(cfg.YEAR)]
    run("asd_new.py：重力仪 ASD（逐块 I_raw / f'(x_mean) + 100 s 拼接 "
        "+ 传递函数修正，按 qc_exclude.txt 剔除）", argv)

    print("\n" + "=" * 72)
    print("ASD 完成，结果在 %s ：" % adir)
    for base, ext in (("fig_asd_new", "png"), ("asd_new_fit", "json"),
                      ("asd_new_100s", "csv"), ("asd_new_acc", "csv"),
                      ("asd_new_x", "csv"), ("qc_psd_blocks", "npz"),
                      ("qc_exclude", "txt"),
                      ("qc_unusual", "txt"), ("qc_summary", "txt"),
                      ("fig_qc_raw_a", "png")):
        q = os.path.join(adir, "%s.%s" % (base, ext))
        print("   %s %s" % ("[√]" if os.path.exists(q) else "[ ]",
                            os.path.basename(q)))
    print("=" * 72)
    print("\n[提示] 想把频带异常和真实地震目录对上（逐条地震出 ASD 图），"
          "运行菜单 [9]，或：\n"
          "         run_pipeline.bat earthquake")


def stage_compare():
    require(["plot_compare.py"])
    interval = int(getattr(cfg, "PRIMARY_INTERVAL", 100))
    data = tagged(cfg.OUT_DIR, "tide_series_ugal", "%ds" % interval, "csv")
    if not os.path.exists(data):
        print("[跳过对比] 缺少 %s（先跑 regress）" % data)
        return
    run("plot_compare.py：理论潮汐 vs 实测重力（逐小时平均，只做 %ds）"
        % interval,
        [PY, os.path.join(cfg.SCRIPT_DIR, "plot_compare.py"),
         "--data", data,
         "--out", cfg.OUT_DIR,
         "--tag", "%ds" % interval,
         "--bin-sec", str(getattr(cfg, "COMPARE_BIN_SEC", 3600.0))])


def cfg_report():
    print("配置 : %s" % cfg.__file__)
    names = [n for n, _ in REQUIRED_CONFIG] + [
        "OUT_DIR", "DATA_DIR", "PRIMARY_INTERVAL", "INTERVALS",
        "ALLAN_INTERVALS", "REG_AUX_LOWPASS_HZ", "ASD_AUX_LOWPASS_HZ",
        "ASD_SEG_SEC_B", "COMPARE_BIN_SEC",
        "QC_BAND", "QC_THRESHOLD", "QC_MIN_DURATION_H", "QC_BLOCK_SEC",
        "QC_OUT_RATE", "QC_RATE_IN"]
    seen = []
    for n in names:
        if n in seen:
            continue
        seen.append(n)
        if not hasattr(cfg, n):
            print("   %-22s = <缺失>   <- 请更新 pipeline_config.py" % n)
            continue
        v = getattr(cfg, n)
        n_def = cfg_source_count(n)
        flag = "" if n_def <= 1 else "   <- 定义了 %d 次！只认最后一个" % n_def
        print("   %-22s = %-28s%s" % (n, v, flag))
    print("")


def stage_status():
    cfg.banner("当前状态")
    cfg_report()
    print("laser 原始记录 : %s" % cfg.LASER_DIR)
    if os.path.isdir(cfg.LASER_DIR):
        names = [n for n in os.listdir(cfg.LASER_DIR)
                 if n.lower().endswith(".txt")]
        print("  文件数       : %d" % len(names))
    for name, _cols in cfg.AUX_SOURCES:
        folder = os.path.join(cfg.REGRESS_DIR, name)
        n = len([x for x in os.listdir(folder) if x.lower().endswith(".txt")]) \
            if os.path.isdir(folder) else 0
        print("%-14s : %s  文件数 %d" % (name, folder, n))

    print("\n中间平均表 : %s" % cfg.WORK_DIR)
    for interval in cfg.INTERVALS:
        tag = "%ds" % int(interval)
        laser = os.path.join(cfg.WORK_DIR, "laser_avg_%s.txt" % tag)
        print("  laser_avg_%-6s %s" % (tag, "有" if os.path.exists(laser) else "缺"))
        for name, _cols in cfg.AUX_SOURCES:
            p = os.path.join(cfg.WORK_DIR, "%s_full_%s.txt" % (name, tag))
            print("    %-16s %s" % (os.path.basename(p),
                                    "有" if os.path.exists(p) else "缺"))

    path, filled, total, ok = tide_state()
    print("\ndata 文件 : %s" % cfg.DATA_DIR)
    if ok:
        print("  data_%ds.txt   %d 行   tide %d/%d %s"
              % (cfg.PRIMARY_INTERVAL, total, filled, total,
                 "已填" if filled else "待填"))
    else:
        print("  data_%ds.txt   还没有" % cfg.PRIMARY_INTERVAL)
    p10 = os.path.join(cfg.DATA_DIR, "data_10s.txt")
    print("  data_10s.txt   %s"
          % ("有" if os.path.exists(p10) else "还没有"))

    print("\n理论潮汐 : %s" % cfg.TIDE_DIR)
    import fill_tide
    for info in fill_tide.discover_tide_files(cfg.TIDE_DIR):
        print("  %-46s 间隔 %-6s 起点 %s  时长 %s h"
              % (os.path.basename(info["path"]),
                 ("%gs" % info["interval"]) if info["interval"] else "?",
                 fill_tide._stamp(info["start"]) if info["start"] else "?",
                 info["hours"] if info["hours"] else "?"))

    model = os.path.join(cfg.OUT_DIR, "regress_model.json")
    print("\n回归结果 : %s   %s"
          % (cfg.OUT_DIR, "已完成" if os.path.exists(model) else "还没有"))


def stage_earthquake():
    require(["earthquake_study.py", "eqcatalog_global.py", "seismo_tt.py",
             "earthquake_decay.py", "detectability.py"])
    adir = getattr(cfg, "ASD_DIR", cfg.OUT_DIR)
    edir = getattr(cfg, "EQ_DIR", os.path.join(adir, "earthquake"))
    cfg.ensure_dirs(edir)

    qc = os.path.join(adir, "qc_band_power.csv")
    if not os.path.exists(qc):
        print("\n[跳过] 缺少 %s\n"
              "        先跑一次菜单 [5] asd —— 它的第一步 qc_raw_a.py "
              "就会产出这个文件。" % qc)
        return

    psd = os.path.join(adir, "qc_psd_blocks.npz")
    if not os.path.exists(psd):
        print("\n[提示] 没有 %s，会从 laser/ 现算一遍逐块 PSD："
              "\n        慢一些（6400 个文件约 1-2 分钟），但结果完全一样。"
              "\n        下次跑菜单 [5] asd 时会自动存下这个缓存。\n" % psd)

    argv = [PY, os.path.join(cfg.SCRIPT_DIR, "earthquake_study.py"),
            "--qc", qc, "--psd", psd, "--out", edir,
            "--min-mag", str(getattr(cfg, "EQ_MIN_MAG", 5.0)),
            "--min-duration-h", str(getattr(cfg, "QC_MIN_DURATION_H", 0.5)),
            "--before", str(getattr(cfg, "EQ_BEFORE_SEC", 300.0)),
            "--coda", str(getattr(cfg, "EQ_CODA_SEC", 900.0)),
            "--vsurf", str(getattr(cfg, "EQ_VSURF_KM_S", 3.20)),
            "--max-peaks", str(int(getattr(
                cfg, "EQ_MAX_PEAKS", getattr(cfg, "EQ_MAX_EVENTS", 30))))]
    st = getattr(cfg, "EQ_STATION", None)
    if st:
        argv += ["--station", "%g,%g" % (float(st[0]), float(st[1]))]
    if getattr(cfg, "YEAR", None):
        argv += ["--year", str(cfg.YEAR)]
    run("earthquake_study.py：频带异常 × 地震目录 -> 逐事件 ASD", argv)

    print("\n" + "=" * 72)
    print("地震研究完成，结果在 %s ：" % edir)
    for q in ("earthquake_match.txt", "earthquake_events.csv",
              "earthquake_summary.txt", "catalog.csv"):
        p = os.path.join(edir, q)
        print("   %s %s" % ("[√]" if os.path.exists(p) else "[ ]", q))
    asd_sub = getattr(cfg, "EQ_ASD_SUBDIR", "earthquake_asd")
    asd_dir2 = (edir if asd_sub in ("", ".") else os.path.join(edir, asd_sub))
    n = len([f for f in os.listdir(asd_dir2)
             if f.startswith("earthquake") and f.endswith(".png")]) \
        if os.path.isdir(asd_dir2) else 0
    print("   %s %s/earthquakeN.png/.csv  %d 组"
          % ("[√]" if n else "[ ]", asd_sub, n))

    tdir = getattr(cfg, "EQ_TIME_DIR", os.path.join(edir, "earthquake_time"))
    cfg.ensure_dirs(tdir)
    dargv = [PY, os.path.join(cfg.SCRIPT_DIR, "earthquake_decay.py"),
             "--qc", qc, "--out", tdir,
             "--psd", os.path.join(adir, "qc_psd_blocks.npz"),
             "--catalog", os.path.join(edir, "catalog.csv"),
             "--band-tmax", getattr(cfg, "EQ_DECAY_BAND_TMAX", "own"),
             "--peak-table", os.path.join(edir, "earthquake_peaks.csv"),
             "--min-duration-h", str(getattr(cfg, "QC_MIN_DURATION_H", 0.5)),
             "--pre-hours", str(getattr(cfg, "EQ_DECAY_PRE_SEC", 1800.0) / 3600.0),
             "--post-hours", str(getattr(cfg, "EQ_DECAY_POST_SEC",
                                         14400.0) / 3600.0)]
    run("earthquake_decay.py：频带能量的 e 指数衰减（求 τ）", dargv)
    for q in ("earthquake_decay.csv", "earthquake_decay.txt",
              "earthquake_decay_bands.csv", "earthquake_decay_bands.txt"):
        print("   %s %s" % ("[√]" if os.path.exists(os.path.join(tdir, q))
                            else "[ ]", q))

    ddir = getattr(cfg, "EQ_DETECT_DIR", os.path.join(edir, "detectability"))
    cfg.ensure_dirs(ddir)
    det_argv = [PY, os.path.join(cfg.SCRIPT_DIR, "detectability.py"),
                "--qc", qc, "--out", ddir,
                "--detect-min-mag",
                str(getattr(cfg, "EQ_DETECT_MIN_MAG", 4.0)),
                "--min-duration-h",
                str(getattr(cfg, "QC_MIN_DURATION_H", 0.5)),
                "--n-random", str(getattr(cfg, "EQ_DETECT_NRAND", 20000))]
    if st:
        det_argv += ["--station", "%g,%g" % (float(st[0]), float(st[1]))]
    _fine = os.path.join(adir, "qc_band_power_fine.csv")
    if os.path.exists(_fine):
        det_argv += ["--fine", _fine]
    run("detectability.py：能量标度律 -> 地震探测阈值", det_argv)
    for q in ("detectability.png", "detectability.txt",
              "detectability_calib.csv", "detectability_events.csv"):
        print("   %s %s" % ("[√]" if os.path.exists(os.path.join(ddir, q))
                            else "[ ]", q))
    print("=" * 72)


def run_one(stage):
    if stage == "check":
        return stage_check()
    if stage == "status":
        stage_status()
        return 0
    if stage == "displacement":
        stage_displacement()
        return 0
    if stage == "earthquake":
        stage_earthquake()
        return 0
    if stage == "asd":
        stage_asd()
        return 0

    if stage in ("build", "all"):
        stage_build()

    if stage in ("regress", "all"):
        if stage == "all":
            _, filled, _total, ok = tide_state()
            if not (ok and filled):
                print("\n[跳过回归] tide 还没填。填好后运行："
                      "run_pipeline.bat regress")
            else:
                stage_regress()
        else:
            _, filled, _total, ok = tide_state()
            if not (ok and filled):
                print("\n[跳过回归] tide 还没填。填好后运行："
                      "run_pipeline.bat regress")
                return 2
            stage_regress()

    if stage in ("allan", "all"):
        stage_allan()
    if stage in ("asd", "all"):
        stage_asd()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="重力仪数据处理全流程")
    ap.add_argument("stage", nargs="?", default=None,
                    choices=["build", "regress", "allan", "asd",
                             "displacement", "earthquake", "all",
                             "status", "check"],
                    help="build=拼数据, regress=回归+潮汐对比, "
                         "allan=Allan 方差, asd=幅度谱密度, "
                         "displacement=激光->位移, "
                         "earthquake=频带异常×地震目录, "
                         "all=build+regress+allan+asd, "
                         "status=看状态, check=检查脚本版本；"
                         "不给就出交互菜单")
    a = ap.parse_args(argv)

    interactive = (sys.stdin is not None and sys.stdin.isatty())

    if a.stage is not None:
        print("\n[阶段] %s" % a.stage)
        rc = run_one(a.stage)
        if not interactive:
            return rc
    elif not interactive:
        print("\n[未执行] 没有指定阶段，而且当前不是交互终端"
              "（stdin 不是 tty）。")
        print("         为避免误跑全流程把 data/ 和 pipeline_out/ 覆盖掉，"
              "这里只打印用法。")
        print("         真要跑全流程请显式写：")
        print("             python script/pipeline.py all")
        print("         交互菜单请在真正的终端里直接运行（双击 "
              "run_pipeline.bat 即可）。\n")
        ap.print_help()
        return 0
    else:
        rc = 0

    while True:
        stage = ask_stage()
        if stage == "quit":
            return rc
        print("\n[阶段] %s" % stage)
        rc = run_one(stage)
        if rc not in (0, 2, 3):
            print("\n[阶段] %s 退出码 %d" % (stage, rc))
        print("")
        try:
            ans = input("回车回到菜单，输入 q 退出 > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "q"
        if ans in ("q", "quit", "exit"):
            return rc


if __name__ == "__main__":
    raise SystemExit(main())
