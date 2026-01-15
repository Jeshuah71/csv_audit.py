#!/usr/bin/env python3
"""
CSV Data Quality Reporter (stdlib-only)

Generates an HTML report with:
- row/column counts
- missingness per column
- inferred type (int/float/date/bool/text)
- numeric stats (min/max/mean/std + median estimate via reservoir sample)
- categorical stats (top values + unique count with cap)
- issue flags (high missing, constant, mixed types, high cardinality)

Usage:
  python csv_audit.py data.csv
  python csv_audit.py data.csv --out report.html --top 12 --sample 7000
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

# --------- Parsing helpers ---------

TRUE_SET = {"true", "t", "yes", "y", "1"}
FALSE_SET = {"false", "f", "no", "n", "0"}

DATE_PATTERNS = [
    # YYYY-MM-DD
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    # YYYY/MM/DD
    re.compile(r"^\d{4}/\d{2}/\d{2}$"),
    # MM/DD/YYYY
    re.compile(r"^\d{2}/\d{2}/\d{4}$"),
]

def parse_date(s: str) -> Optional[date]:
    s = s.strip()
    if not s:
        return None
    if DATE_PATTERNS[0].match(s):
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    if DATE_PATTERNS[1].match(s):
        y, m, d = s.split("/")
        return date(int(y), int(m), int(d))
    if DATE_PATTERNS[2].match(s):
        m, d, y = s.split("/")
        return date(int(y), int(m), int(d))
    return None

def parse_bool(s: str) -> Optional[bool]:
    t = s.strip().lower()
    if t in TRUE_SET:
        return True
    if t in FALSE_SET:
        return False
    return None

def parse_int(s: str) -> Optional[int]:
    t = s.strip()
    if not t:
        return None
    # Avoid treating "0012" as int? We allow it.
    try:
        # Reject floats like "3.0"
        if re.match(r"^[+-]?\d+$", t):
            return int(t)
    except Exception:
        return None
    return None

def parse_float(s: str) -> Optional[float]:
    t = s.strip()
    if not t:
        return None
    try:
        # Allow scientific notation
        v = float(t)
        if math.isfinite(v):
            return v
    except Exception:
        return None
    return None

def is_missing(s: str) -> bool:
    return s is None or s.strip() == ""


# --------- Streaming stats ---------

@dataclass
class RunningNumeric:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    vmin: Optional[float] = None
    vmax: Optional[float] = None

    def add(self, x: float) -> None:
        self.n += 1
        if self.vmin is None or x < self.vmin:
            self.vmin = x
        if self.vmax is None or x > self.vmax:
            self.vmax = x
        # Welford
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def variance(self) -> Optional[float]:
        if self.n < 2:
            return None
        return self.m2 / (self.n - 1)

    def std(self) -> Optional[float]:
        v = self.variance()
        return math.sqrt(v) if v is not None else None


@dataclass
class ReservoirSample:
    k: int
    n_seen: int = 0
    sample: List[float] = field(default_factory=list)

    def add(self, x: float) -> None:
        self.n_seen += 1
        if len(self.sample) < self.k:
            self.sample.append(x)
            return
        j = random.randint(1, self.n_seen)
        if j <= self.k:
            self.sample[j - 1] = x

    def median_estimate(self) -> Optional[float]:
        if not self.sample:
            return None
        s = sorted(self.sample)
        mid = len(s) // 2
        if len(s) % 2 == 1:
            return s[mid]
        return (s[mid - 1] + s[mid]) / 2.0


@dataclass
class ColumnProfile:
    name: str
    total: int = 0
    missing: int = 0

    # type counts
    int_ok: int = 0
    float_ok: int = 0
    bool_ok: int = 0
    date_ok: int = 0
    text_ok: int = 0

    numeric: RunningNumeric = field(default_factory=RunningNumeric)
    numeric_sample: ReservoirSample = field(default_factory=lambda: ReservoirSample(k=5000))

    date_min: Optional[date] = None
    date_max: Optional[date] = None

    # categorical
    top_counter: Counter = field(default_factory=Counter)
    top_limit: int = 10
    unique_cap: int = 50000
    uniques_seen: set = field(default_factory=set)
    unique_overflow: bool = False

    # constant detection
    first_non_missing: Optional[str] = None
    constant: bool = True

    def observe(self, raw: str) -> None:
        self.total += 1
        if is_missing(raw):
            self.missing += 1
            return

        val = raw.strip()

        if self.first_non_missing is None:
            self.first_non_missing = val
        elif self.constant and val != self.first_non_missing:
            self.constant = False

        # Unique tracking (capped)
        if not self.unique_overflow:
            if len(self.uniques_seen) < self.unique_cap:
                self.uniques_seen.add(val)
            else:
                self.unique_overflow = True

        # Top values tracking (unbounded Counter is okay-ish; but we keep it trimmed)
        self.top_counter[val] += 1
        if len(self.top_counter) > max(5000, self.top_limit * 400):
            # trim occasionally
            for k, _ in self.top_counter.most_common()[max(2000, self.top_limit * 200):]:
                del self.top_counter[k]

        # Type inference tries (order matters)
        b = parse_bool(val)
        if b is not None:
            self.bool_ok += 1
            return

        d = parse_date(val)
        if d is not None:
            self.date_ok += 1
            if self.date_min is None or d < self.date_min:
                self.date_min = d
            if self.date_max is None or d > self.date_max:
                self.date_max = d
            return

        i = parse_int(val)
        if i is not None:
            self.int_ok += 1
            self.float_ok += 1  # int is also float-compatible
            fx = float(i)
            self.numeric.add(fx)
            self.numeric_sample.add(fx)
            return

        f = parse_float(val)
        if f is not None:
            self.float_ok += 1
            self.numeric.add(f)
            self.numeric_sample.add(f)
            return

        self.text_ok += 1

    def inferred_type(self) -> str:
        non_missing = self.total - self.missing
        if non_missing <= 0:
            return "empty"

        # Prefer more specific types if they dominate
        # If many floats and few text -> numeric
        # If many dates -> date, etc.
        scores = {
            "bool": self.bool_ok,
            "date": self.date_ok,
            "int": self.int_ok,
            "float": self.float_ok,
            "text": self.text_ok,
        }
        best = max(scores.items(), key=lambda kv: kv[1])[0]

        # If text appears a lot, it wins
        # If mixed numeric/text, call it "mixed"
        if self.text_ok > 0 and (self.float_ok + self.int_ok + self.date_ok + self.bool_ok) > 0:
            # If text is small minority, still allow numeric/date/bool
            if self.text_ok / non_missing < 0.05:
                pass
            else:
                return "mixed"
        return best

    def unique_count(self) -> str:
        if self.missing == self.total:
            return "0"
        if self.unique_overflow:
            return f">= {self.unique_cap}"
        return str(len(self.uniques_seen))

    def top_values(self) -> List[Tuple[str, int]]:
        return self.top_counter.most_common(self.top_limit)

    def issue_flags(self) -> List[str]:
        flags: List[str] = []
        non_missing = self.total - self.missing
        if self.total > 0:
            miss_pct = self.missing / self.total
            if miss_pct >= 0.2:
                flags.append(f"high missing ({miss_pct:.0%})")
        if non_missing > 0 and self.constant:
            flags.append("constant")
        t = self.inferred_type()
        if t == "mixed":
            flags.append("mixed types")
        # high cardinality if uniques ~= non-missing
        try:
            if not self.unique_overflow and non_missing > 0:
                if len(self.uniques_seen) / non_missing >= 0.8 and non_missing >= 50:
                    flags.append("high cardinality")
        except Exception:
            pass
        return flags


# --------- HTML report ---------

def esc(s: Any) -> str:
    return html.escape("" if s is None else str(s))

def fmt_num(x: Optional[float]) -> str:
    if x is None:
        return ""
    if abs(x) >= 1e9 or (abs(x) > 0 and abs(x) < 1e-4):
        return f"{x:.4g}"
    return f"{x:,.4f}".rstrip("0").rstrip(".")

def build_html(
    input_path: str,
    row_count: int,
    profiles: List[ColumnProfile],
    delimiter: str,
    encoding: str,
) -> str:
    file_size = os.path.getsize(input_path) if os.path.exists(input_path) else 0
    cols = len(profiles)

    rows_html = []
    for p in profiles:
        non_missing = p.total - p.missing
        miss_pct = (p.missing / p.total * 100.0) if p.total else 0.0
        itype = p.inferred_type()

        median = p.numeric_sample.median_estimate() if itype in {"int", "float"} else None

        top = p.top_values()
        top_str = ", ".join([f"{esc(k)} ({v})" for k, v in top])

        flags = p.issue_flags()
        flags_str = ", ".join(flags)

        date_range = ""
        if itype == "date":
            date_range = f"{esc(p.date_min)} → {esc(p.date_max)}" if p.date_min or p.date_max else ""

        rows_html.append(f"""
        <tr>
          <td class="mono">{esc(p.name)}</td>
          <td>{esc(itype)}</td>
          <td class="right">{p.total}</td>
          <td class="right">{p.missing} <span class="muted">({miss_pct:.1f}%)</span></td>
          <td class="right">{esc(p.unique_count())}</td>
          <td class="right">{fmt_num(p.numeric.vmin) if itype in {"int","float"} else ""}</td>
          <td class="right">{fmt_num(p.numeric.vmax) if itype in {"int","float"} else ""}</td>
          <td class="right">{fmt_num(p.numeric.mean) if itype in {"int","float"} and p.numeric.n > 0 else ""}</td>
          <td class="right">{fmt_num(p.numeric.std()) if itype in {"int","float"} else ""}</td>
          <td class="right">{fmt_num(median) if itype in {"int","float"} else ""}</td>
          <td class="mono">{date_range}</td>
          <td class="wrap">{top_str}</td>
          <td class="warn">{esc(flags_str)}</td>
        </tr>
        """)

    css = """
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; color: #111; }
    h1 { margin: 0 0 6px 0; font-size: 22px; }
    .meta { color: #333; margin-bottom: 16px; }
    .card { border: 1px solid #ddd; border-radius: 10px; padding: 14px 16px; margin: 14px 0; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border-bottom: 1px solid #eee; padding: 8px 10px; vertical-align: top; }
    th { text-align: left; font-size: 12px; letter-spacing: .02em; color: #333; position: sticky; top: 0; background: white; }
    .right { text-align: right; white-space: nowrap; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
    .muted { color: #666; }
    .wrap { max-width: 360px; }
    .warn { color: #8a2b2b; }
    .small { font-size: 12px; color: #555; }
    input { padding: 8px 10px; border: 1px solid #ccc; border-radius: 8px; width: 320px; }
    """

    js = """
    function filterTable() {
      const q = document.getElementById('q').value.toLowerCase();
      const rows = document.querySelectorAll('#tbl tbody tr');
      rows.forEach(r => {
        const name = r.children[0].innerText.toLowerCase();
        const type = r.children[1].innerText.toLowerCase();
        const flags = r.children[12].innerText.toLowerCase();
        const show = name.includes(q) || type.includes(q) || flags.includes(q);
        r.style.display = show ? '' : 'none';
      });
    }
    """

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>CSV Audit Report - {esc(os.path.basename(input_path))}</title>
  <style>{css}</style>
</head>
<body>
  <h1>CSV Audit Report</h1>
  <div class="meta">
    <div><b>File:</b> {esc(input_path)}</div>
    <div><b>Rows:</b> {row_count:,} &nbsp; <b>Columns:</b> {cols} &nbsp; <b>Size:</b> {file_size:,} bytes</div>
    <div><b>Delimiter:</b> {esc(delimiter)} &nbsp; <b>Encoding:</b> {esc(encoding)}</div>
  </div>

  <div class="card">
    <div class="small"><b>Filter:</b> type a column name / type / flag</div>
    <input id="q" oninput="filterTable()" placeholder="e.g. date, missing, user_id..." />
  </div>

  <div class="card">
    <table id="tbl">
      <thead>
        <tr>
          <th>Column</th>
          <th>Type</th>
          <th class="right">Total</th>
          <th class="right">Missing</th>
          <th class="right">Unique</th>
          <th class="right">Min</th>
          <th class="right">Max</th>
          <th class="right">Mean</th>
          <th class="right">Std</th>
          <th class="right">Median*</th>
          <th>Date range</th>
          <th>Top values</th>
          <th>Flags</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
    <p class="small">*Median is an estimate from a reservoir sample (fast + memory-safe).</p>
  </div>

  <script>{js}</script>
</body>
</html>
"""


# --------- Main ---------

def audit_csv(
    path: str,
    out_path: str,
    delimiter: str,
    encoding: str,
    top_n: int,
    sample_k: int,
    unique_cap: int,
    max_rows: Optional[int],
) -> None:
    with open(path, "r", encoding=encoding, newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        try:
            header = next(reader)
        except StopIteration:
            raise SystemExit("CSV appears empty.")

        profiles = [
            ColumnProfile(name=h, top_limit=top_n, unique_cap=unique_cap,
                          numeric_sample=ReservoirSample(k=sample_k))
            for h in header
        ]

        row_count = 0
        for row in reader:
            row_count += 1
            if max_rows is not None and row_count > max_rows:
                break

            # Pad/truncate to header length
            if len(row) < len(profiles):
                row = row + [""] * (len(profiles) - len(row))
            elif len(row) > len(profiles):
                row = row[: len(profiles)]

            for p, cell in zip(profiles, row):
                p.observe(cell)

    report = build_html(path, row_count, profiles, delimiter, encoding)
    with open(out_path, "w", encoding="utf-8") as out:
        out.write(report)

    print(f"Wrote report: {out_path} (rows analyzed: {row_count:,})")


def main() -> None:
    ap = argparse.ArgumentParser(description="CSV Data Quality Reporter (HTML output, stdlib-only).")
    ap.add_argument("csv_path", help="Path to input CSV")
    ap.add_argument("--out", default="csv_audit_report.html", help="Output HTML path")
    ap.add_argument("--delimiter", default=",", help="CSV delimiter (default: ,)")
    ap.add_argument("--encoding", default="utf-8", help="File encoding (default: utf-8)")
    ap.add_argument("--top", type=int, default=10, help="Top N values per column (default: 10)")
    ap.add_argument("--sample", type=int, default=5000, help="Reservoir sample size for median (default: 5000)")
    ap.add_argument("--unique-cap", type=int, default=50000, help="Cap unique tracking per column (default: 50000)")
    ap.add_argument("--max-rows", type=int, default=None, help="Max rows to analyze (default: all)")
    args = ap.parse_args()

    if not os.path.exists(args.csv_path):
        raise SystemExit(f"File not found: {args.csv_path}")

    audit_csv(
        path=args.csv_path,
        out_path=args.out,
        delimiter=args.delimiter,
        encoding=args.encoding,
        top_n=max(1, args.top),
        sample_k=max(100, args.sample),
        unique_cap=max(1000, args.unique_cap),
        max_rows=args.max_rows,
    )

if __name__ == "__main__":
    main()
