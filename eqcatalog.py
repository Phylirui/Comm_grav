#!/usr/bin/env python3

from __future__ import annotations

import html as _html
import os
import re
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

from datetime import datetime

_TIME_FMTS = ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S",
              "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M",
              "%Y-%m-%d %H:%M", "%Y%m%d-%H%M%S", "%y%m%d-%H%M%S",
              "%Y-%m-%d %H:%M:%S.%f")
_TIME_PAIRS = ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S",
               "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M")

CENC_URL = "https://data.earthquake.cn/datashare/report.shtml?PAGEID=zxdzall"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36")

MAG_HEADER_RE = re.compile(
    r"震级|震\s*级|magnitude|\bmag\b|^m$|^ms$|^mb$|^mw$", re.I)


def is_url(s):
    return isinstance(s, str) and s.lower().startswith(("http://", "https://"))


def fetch_catalog(url=None, pagesize=2000, timeout=90.0, save=None,
                  verbose=True):
    import urllib.request

    url = url or CENC_URL
    if pagesize and "catalog_PAGESIZE" not in url:
        url = "%s%scatalog_PAGESIZE=%d" % (url,
                                           "&" if "?" in url else "?", int(pagesize))
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Referer": CENC_URL,
        "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9",
    })
    if verbose:
        print("[eqcatalog] 下载 %s" % url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    if verbose:
        print("            收到 %.1f KB" % (len(raw) / 1024.0))
    if save:
        with open(save, "wb") as f:
            f.write(raw)
        if verbose:
            print("            已存到 %s" % save)
    return raw, url


def _to_epoch(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    t = _parse_dt(str(v))
    if t is not None:
        return t
    for f in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
        try:
            return datetime.strptime(str(v).strip(), f).timestamp()
        except ValueError:
            pass
    raise SystemExit("[eqcatalog] 认不出时间：%r" % v)


def _fmt_any(v):
    if v is None:
        return "(不限)"
    try:
        return datetime.fromtimestamp(_to_epoch(v)).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(v)


def _parse_dt(text):
    s = str(text).strip().replace("\u3000", " ")
    for f in _TIME_FMTS:
        try:
            return datetime.strptime(s, f).timestamp()
        except ValueError:
            pass
    return None


def _find_time(fields):
    for i, f in enumerate(fields):
        t = _parse_dt(f)
        if t is not None:
            return t, (i, i)
    for i in range(len(fields) - 1):
        joined = str(fields[i]).strip() + " " + str(fields[i + 1]).strip()
        for fmt in _TIME_PAIRS:
            try:
                return (datetime.strptime(joined, fmt).timestamp(), (i, i + 1))
            except ValueError:
                pass
    return None, None


def _cell_text(v):
    if v is None:
        return ""
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v).strip()


def read_text_table(raw_bytes):
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw_bytes.decode("utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "\t" in s:
            cells = [c.strip() for c in s.split("\t")]
        elif "," in s:
            cells = [c.strip().strip('"') for c in s.split(",")]
        else:
            cells = s.split()
        cells = [c for c in cells if c != ""]
        if cells:
            rows.append(cells)
    return rows


def read_html_table(raw_bytes):
    from html.parser import HTMLParser

    class T(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.tables, self.cur, self.row, self.cell = [], None, None, None
            self.depth = 0

        def handle_starttag(self, tag, attrs):
            tag = tag.lower()
            if tag == "table":
                self.depth += 1
                if self.cur is None:
                    self.cur = []
            elif tag == "tr" and self.cur is not None:
                self.row = []
            elif tag in ("td", "th") and self.row is not None:
                self.cell = []

        def handle_endtag(self, tag):
            tag = tag.lower()
            if tag == "table":
                self.depth -= 1
                if self.cur is not None and self.depth <= 0:
                    self.tables.append(self.cur)
                    self.cur = None
            elif tag == "tr" and self.row is not None:
                cells = [x.strip() for x in self.row if x.strip() != ""]
                if cells:
                    self.cur.append(cells)
                self.row = None
            elif tag in ("td", "th") and self.cell is not None:
                self.row.append("".join(self.cell))
                self.cell = None

        def handle_data(self, data):
            if self.cell is not None:
                self.cell.append(data)

    p = T()
    p.feed(raw_bytes.decode("utf-8", errors="replace"))
    if not p.tables:
        return []
    return max(p.tables, key=len)


def read_xlsx(path):
    import zipfile
    import xml.etree.ElementTree as ET

    def local(tag):
        return tag.split("}")[-1]

    def col_index(ref):
        n = 0
        for ch in ref:
            if ch.isalpha():
                n = n * 26 + (ord(ch.upper()) - 64)
            else:
                break
        return max(n - 1, 0)

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root:
                if local(si.tag) != "si":
                    continue
                shared.append("".join(t.text or "" for t in si.iter()
                                      if local(t.tag) == "t"))
        sheets = sorted(n for n in names
                        if n.startswith("xl/worksheets/sheet") and
                        n.endswith(".xml"))
        if not sheets:
            return []
        root = ET.fromstring(z.read(sheets[0]))
        rows = []
        for r in root.iter():
            if local(r.tag) != "row":
                continue
            cells = {}
            for c in r:
                if local(c.tag) != "c":
                    continue
                ref = c.get("r") or ""
                ctype = c.get("t")
                text = None
                for child in c:
                    if local(child.tag) == "v":
                        text = child.text
                    elif local(child.tag) == "is":
                        text = "".join(t.text or "" for t in child.iter()
                                       if local(t.tag) == "t")
                if text is None:
                    continue
                if ctype == "s":
                    try:
                        text = shared[int(text)]
                    except (ValueError, IndexError):
                        pass
                cells[col_index(ref)] = _cell_text(text)
            if cells:
                n = max(cells) + 1
                rows.append([cells.get(i, "") for i in range(n)])
    return rows


def read_xls(path):
    try:
        import xlrd
    except ImportError:
        raise SystemExit(
            "[eqcatalog] %s 是老式 .xls（BIFF 二进制），需要 xlrd 才能读：\n"
            "    pip install xlrd==1.2.0\n"
            "  或者用 Excel 把它另存为 .xlsx / .csv 再跑。" % path)
    book = xlrd.open_workbook(path)
    sheet = book.sheet_by_index(0)
    rows = []
    for i in range(sheet.nrows):
        cells = [_cell_text(v) for v in sheet.row_values(i)]
        cells = [c for c in cells if c != ""]
        if cells:
            rows.append(cells)
    return rows


def read_table(path):
    with open(path, "rb") as f:
        head = f.read(8)
        f.seek(0)
        raw = f.read()
    if head.startswith(b"PK\x03\x04"):
        return read_xlsx(path)
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return read_xls(path)
    low = raw[:4096].lstrip().lower()
    if low.startswith(b"<") or b"<table" in low or b"<html" in low:
        rows = read_html_table(raw)
        if rows:
            return rows
    return read_text_table(raw)


def load_catalog(path, mag_col=None, verbose=True, pagesize=2000, save=None,
                 start=None, end=None, timeout=90.0):
    src = path
    if is_url(path):
        raw, src = fetch_catalog(path, pagesize=pagesize, save=save,
                                 timeout=timeout, verbose=verbose)
        rows = read_html_table(raw)
        if not rows:
            rows = read_text_table(raw)
    else:
        if not os.path.exists(path):
            raise SystemExit("[eqcatalog] 找不到 %s" % path)
        rows = read_table(path)
    if not rows:
        raise SystemExit("[eqcatalog] %s 里没读到表格内容" % path)

    parsed = []
    header = None
    used_time_cols = set()
    for r in rows:
        t, span = _find_time(r)
        if t is None:
            if header is None and len(r) >= 3:
                header = r
            continue
        used_time_cols.update(range(span[0], span[1] + 1))
        parsed.append((t, r))
    if not parsed:
        raise SystemExit("[eqcatalog] %s 里没解析出带时间的行" % path)
    parsed.sort(key=lambda x: x[0])

    ncol = max(len(r) for _t, r in parsed)

    cand, how = None, ""
    if mag_col is not None:
        cand, how = int(mag_col) - 1, "命令行指定"
    else:
        if header and len(header) >= ncol:
            for j, name in enumerate(header):
                if j in used_time_cols:
                    continue
                if MAG_HEADER_RE.search(str(name)):
                    cand, how = j, "表头「%s」" % str(name).strip()
                    break
        if cand is None:
            best = None
            for j in range(ncol):
                if j in used_time_cols:
                    continue
                vals = []
                for _t, r in parsed:
                    if j < len(r):
                        try:
                            vals.append(float(r[j]))
                        except ValueError:
                            pass
                if len(vals) < max(3, 0.5 * len(parsed)):
                    continue
                med = sorted(vals)[len(vals) // 2]
                if 0.5 <= med <= 10.0:
                    best = j
            cand = best
            how = "自动（数值在 0.5~10 且最靠后）" if best is not None else ""

    name_col = None
    if header and len(header) >= ncol:
        for j, name in enumerate(header):
            if re.search(r"位置|地点|地名|place|location|region", str(name), re.I):
                name_col = j
                break
    if name_col is None:
        name_col = ncol - 1

    out = []
    for t, r in parsed:
        mag = None
        if cand is not None and cand < len(r):
            try:
                mag = float(r[cand])
            except ValueError:
                mag = None
        label = str(r[name_col]) if name_col < len(r) else " ".join(r[:3])
        out.append((t, mag, label))

    if start is not None or end is not None:
        lo = _to_epoch(start) if start is not None else float("-inf")
        hi = _to_epoch(end) if end is not None else float("inf")
        n0 = len(out)
        out = [e for e in out if lo <= e[0] <= hi]
        if verbose:
            print("            时间过滤 : %s .. %s  -> %d / %d 条"
                  % (_fmt_any(start), _fmt_any(end), len(out), n0))

    if verbose:
        print("[eqcatalog] %s" % src)
        print("            格式     : %s"
              % ("网页表格" if is_url(path) else _format_name(path)))
        print("            事件     : %d 条" % len(out))
        if cand is not None:
            print("            震级列   : 第 %d 列（%s）" % (cand + 1, how))
        else:
            print("            震级列   : 没认出来（只有时间可用，"
                  "可以用 --mag-col 指定）")
        if header:
            print("            表头     : %s" % " | ".join(str(x) for x in header))
        if out:
            print("            时间范围 : %s .. %s"
                  % (datetime.fromtimestamp(out[0][0]).strftime("%Y-%m-%d %H:%M"),
                     datetime.fromtimestamp(out[-1][0]).strftime("%Y-%m-%d %H:%M")))
            mags = [m for _t, m, _l in out if m is not None]
            if mags:
                print("            震级范围 : %.1f .. %.1f（%d 条有震级）"
                      % (min(mags), max(mags), len(mags)))
            for t, mag, label in out[-3:]:
                print("              最新: %s  %s  %s"
                      % (datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S"),
                         ("M%.1f" % mag) if mag is not None else "M?", label))
    return out


def _format_name(path):
    with open(path, "rb") as f:
        head = f.read(8)
    if head.startswith(b"PK\x03\x04"):
        return "xlsx"
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls (BIFF)"
    with open(path, "rb") as f:
        low = f.read(4096).lstrip().lower()
    if low.startswith(b"<") or b"<table" in low:
        return "HTML 表格（可能后缀是 .xls）"
    return "文本 (csv/tsv)"


def spans_from_events(events, before=300.0, after=None,
                      mag_after=(600.0, 600.0), min_mag=None):
    spans = []
    n_used = n_skip = 0
    for t, mag, _label in events:
        if min_mag is not None and mag is not None and mag < min_mag:
            n_skip += 1
            continue
        if after is not None:
            tail = float(after)
        else:
            a, b = mag_after
            tail = float(a) + float(b) * (mag if mag is not None else 0.0)
        spans.append((t - float(before), t + tail))
        n_used += 1
    return spans, n_used, n_skip


def merge_spans(spans, gap=0.0):
    if not spans:
        return []
    ss = sorted(spans)
    out = [list(ss[0])]
    for a, b in ss[1:]:
        if a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="解析地震目录")
    ap.add_argument("path", nargs="?", default=None,
                    help="本地文件，或网址；不给就用国家地震科学数据中心的默认网址")
    ap.add_argument("--url", default=None, help="直接指定网址")
    ap.add_argument("--pagesize", type=int, default=2000,
                    help="网址模式下一页拉多少条，默认 2000（约 23 个月）")
    ap.add_argument("--save", default=None, help="把下载到的原始网页存一份")
    ap.add_argument("--start", default=None, help="只保留这个时刻之后的事件")
    ap.add_argument("--end", default=None, help="只保留这个时刻之前的事件")
    ap.add_argument("--mag-col", type=int, default=None)
    ap.add_argument("--before", type=float, default=300.0)
    ap.add_argument("--after", type=float, default=None)
    ap.add_argument("--min-mag", type=float, default=None)
    a = ap.parse_args()
    src = a.url or a.path or CENC_URL
    ev = load_catalog(src, a.mag_col, pagesize=a.pagesize, save=a.save,
                      start=a.start, end=a.end)
    sp, used, skip = spans_from_events(ev, a.before, a.after,
                                       min_mag=a.min_mag)
    sp = merge_spans(sp)
    tot = sum(b - x for x, b in sp)
    print("\n剔除时段：%d 段（用 %d 条，跳过 %d 条），合计 %.2f h"
          % (len(sp), used, skip, tot / 3600.0))
    for x, b in sp[:15]:
        print("  %s .. %s  (%.1f min)"
              % (datetime.fromtimestamp(x).strftime("%Y-%m-%d %H:%M:%S"),
                 datetime.fromtimestamp(b).strftime("%Y-%m-%d %H:%M:%S"),
                 (b - x) / 60.0))
    if len(sp) > 15:
        print("  ...")
