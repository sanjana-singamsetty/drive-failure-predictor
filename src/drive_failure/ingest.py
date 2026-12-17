"""Stream Backblaze drive-stats quarters straight from the remote zip, keeping a fixed drive sample.

The quarterly zips are 1-2 GB each and the disk may be small, so nothing is saved: curl streams the
zip into bsdtar, which unpacks the daily CSVs to a pipe, and only the rows of drives in a
deterministic hash sample are kept (needs `curl` and `bsdtar`, both standard on macOS; on Linux
install libarchive-tools). One compact file per quarter is written. A drive is in the sample iff crc32(serial) % 1000 < SAMPLE_PER_MILLE, so the same drive is
kept in every quarter and the sample is uniform over drives (failure prevalence is preserved).
"""
from __future__ import annotations

import io
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{q}.zip"
QUARTERS = ["Q4_2025", "Q1_2026", "Q2_2026", "Q3_2026"]
SAMPLE_PER_MILLE = 50  # 5% of drives
SMART = [5, 9, 187, 188, 193, 194, 197, 198, 199, 241]
COLS = ["date", "serial_number", "model", "capacity_bytes", "failure"] + [f"smart_{i}_raw" for i in SMART]


def in_sample(serials: pd.Series, per_mille: int = SAMPLE_PER_MILLE) -> np.ndarray:
    return np.array([zlib.crc32(s.encode()) % 1000 < per_mille for s in serials.astype(str)])


def _keep(serial: str, per_mille: int) -> bool:
    return zlib.crc32(serial.encode()) % 1000 < per_mille


def ingest_quarter(q: str, out_dir: Path, per_mille: int = SAMPLE_PER_MILLE, log=print) -> Path:
    """`curl <zip> | bsdtar -xOf -` streams every daily CSV of the quarter to stdout without touching
    disk; each line is kept only if its drive is in the sample. A new header line starts a new
    segment (columns can change between days), so each segment is parsed with its own header."""
    out = out_dir / f"{q}.csv.gz"
    if out.exists():
        return out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = f"curl -sSfL --retry 5 '{BASE.format(q=q)}' | bsdtar -xOf - '*.csv'"
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    segments, header, kept, n_lines, n_days = [], None, [], 0, 0
    for line in proc.stdout:
        if line.startswith("date,"):
            if header is not None and kept:
                segments.append((header, kept))
            header, kept = line, []
            n_days += 1
            if n_days % 10 == 0:
                log(f"{q}: {n_days} days, {n_lines} lines, {time.time() - t0:.0f}s")
            continue
        n_lines += 1
        parts = line.split(",", 2)
        if len(parts) > 2 and _keep(parts[1], per_mille):
            kept.append(line)
    if header is not None and kept:
        segments.append((header, kept))
    if proc.wait() != 0:
        raise RuntimeError(f"{q}: download/extract failed")
    frames = []
    for h, lines in segments:
        df = pd.read_csv(io.StringIO(h + "".join(lines)), usecols=lambda c: c in COLS,
                         dtype={"serial_number": str, "model": str})
        for c in COLS:
            if c not in df.columns:
                df[c] = np.nan
        frames.append(df[COLS])
    tmp = out.with_suffix(".tmp")
    pd.concat(frames).to_csv(tmp, index=False, compression="gzip")
    tmp.rename(out)
    log(f"{q}: {n_days} days, {n_lines} lines, kept {sum(len(f) for f in frames)} rows -> {out} in {time.time() - t0:.0f}s")
    return out


if __name__ == "__main__":
    qs = sys.argv[1:] or QUARTERS
    for q in qs:
        ingest_quarter(q, Path("data/raw"))
