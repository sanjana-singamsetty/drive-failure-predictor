"""drive-failure CLI: ingest | evaluate | report | all."""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="drive-failure", description=__doc__)
    ap.add_argument("--root", default=".")
    sub = ap.add_subparsers(dest="cmd", required=True)
    si = sub.add_parser("ingest", help="stream Backblaze quarters into data/raw (5% drive sample)")
    si.add_argument("quarters", nargs="*")
    sub.add_parser("evaluate", help="train, evaluate, export ONNX -> results/")
    sub.add_parser("report", help="reports/REPORT.md from results/")
    sub.add_parser("all")
    a = ap.parse_args(argv)
    root = Path(a.root)
    raw, results, reports = root / "data" / "raw", root / "results", root / "reports"
    if a.cmd in ("ingest", "all"):
        from .ingest import QUARTERS, ingest_quarter

        for q in (getattr(a, "quarters", None) or QUARTERS):
            ingest_quarter(q, raw)
    if a.cmd in ("evaluate", "all"):
        from .evaluate import run
        from .export import run as export

        res, clf, df, X = run(raw, results)
        if not export(root, clf, X, res)["parity_ok"]:
            return 3
    if a.cmd in ("report", "all"):
        from .report import run as report

        report(results, reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
