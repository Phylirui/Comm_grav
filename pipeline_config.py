#!/usr/bin/env python3

from __future__ import annotations

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("TIDE_ROOT") or os.path.dirname(SCRIPT_DIR)

LASER_DIR = os.path.join(ROOT, "laser")
TIDE_DIR = os.path.join(ROOT, "Theory_tide")
DATA_DIR = os.path.join(ROOT, "data")
WORK_DIR = os.path.join(DATA_DIR, "intermediate")
OUT_DIR = os.path.join(ROOT, "pipeline_out")


def _regress_dir():
    for name in ("Regress_Data", "Regress Data"):
        path = os.path.join(ROOT, name)
        if os.path.isdir(path):
            return path
    return os.path.join(ROOT, "Regress_Data")


REGRESS_DIR = _regress_dir()

YEAR = 2026

START_TIME = None

TIME_FORMAT = "%Y/%m/%d-%H:%M:%S"

INTERVALS = [100, 10]
PRIMARY_INTERVAL = 100

AUX_SOURCES = [
    ("temperature", [1, 2, 3, 4]),
    ("pressure",    [1]),
    ("magnet",      [1, 2, 3]),
]

TIDE_PLACEHOLDER = float("nan")

TIDE_AUTO_FILL = True

TIDE_10S_FROM_100S = True

MAX_INTERP_GAP_SEC = 3600.0

TRUNCATE_AT_FIRST_GAP = True

ALLAN_INTERVALS = [10]

DISPLACEMENT_DIR = os.path.join(ROOT, "displacement")
DISPLACEMENT_CALIB_INTERVAL = 10
DISPLACEMENT_RATE_HZ = 20.0
DISPLACEMENT_BLOCK_SEC = 500.0

ASD_SEG_SEC_B = 400.0
ASD_NOMINAL_F0 = 1.8
ASD_FIT_HALF_WIDTH = 0.35

QC_BAND = (0.03, 0.08)
QC_THRESHOLD = 3.0
QC_MIN_DURATION_H = 0.5
QC_BLOCK_SEC = 400.0
QC_OUT_RATE = 20.0
QC_RATE_IN = 100.0

REG_AUX_LOWPASS_HZ = 1e-3

ALLAN_DIR = os.path.join(OUT_DIR, "Allan")
ASD_DIR = os.path.join(OUT_DIR, "ASD")

EQ_DIR = os.path.join(ASD_DIR, "earthquake")
EQ_STATION = (32.06, 118.80)
EQ_MIN_MAG = 5.0
EQ_BEFORE_SEC = 300.0
EQ_CODA_SEC = 900.0
EQ_VSURF_KM_S = 3.20
EQ_MAX_EVENTS = 30
EQ_CATALOG_CACHE = "catalog.csv"

ASD_AUX_LOWPASS_HZ = 1e-3

COMPARE_BIN_SEC = 3600.0

F0 = 1.8
W0_2 = (2.0 * 3.141592653589793 * F0) ** 2
UGAL_PER_NM = W0_2 / 10.0

SPIKE = dict(
    threshold=20.0,
    col=2,
    both_sides=True,
    folders=["pressure"],
)

PROGRESS_EVERY = 500
VERBOSE = True


def ensure_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def banner(text, char="="):
    line = char * 72
    print("\n" + line)
    print(text)
    print(line)


if __name__ == "__main__":
    print("SCRIPT_DIR :", SCRIPT_DIR)
    print("ROOT       :", ROOT)
    print("LASER_DIR  :", LASER_DIR)
    print("REGRESS_DIR:", REGRESS_DIR)
    print("TIDE_DIR   :", TIDE_DIR)
    print("DATA_DIR   :", DATA_DIR)
    print("WORK_DIR   :", WORK_DIR)
    print("OUT_DIR    :", OUT_DIR)
    print("YEAR       :", YEAR)
    print("START_TIME :", START_TIME)
    print("INTERVALS  :", INTERVALS)
    print("F0         :", F0, " -> 1 nm =", UGAL_PER_NM, "uGal")
    print("AUX_SOURCES:", AUX_SOURCES)
