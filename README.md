# Comm_grav

Analysis code for "Continuous observation of Earth tides and teleseismic waves with a room-temperature levitated oscillator".

## Contents

- `pipeline.py` — main processing pipeline (entry point)
- `asd_new.py` — ASD and Allan deviation estimation
- `calib.py` — detector calibration
- `fill_tide.py` — Earth tide modelling and removal
- `earthquake_study.py`, `earthquake_decay.py` — teleseismic event detection and decay analysis
- `eqcatalog*.py`, `psd_check.py`, `qc_raw_a.py` — event catalogues and quality control
- `plot_compare.py`, `merge_average.py` — figure generation and averaging

## Requirements

- Python 3.11
- numpy, scipy, matplotlib, pandas

```bash
pip install -r requirements.txt
