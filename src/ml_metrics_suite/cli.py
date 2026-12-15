"""CLI for ml-metrics-suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import classification_report


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-metrics-suite", description="Compute binary classification metrics."
    )
    p.add_argument("data", nargs="?", default="-", type=Path)
    p.add_argument("--label", default="label")
    p.add_argument("--score", default="score")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        text = sys.stdin.read() if str(args.data) == "-" else args.data.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        labels = [int(r[args.label]) for r in rows]
        scores = [float(r[args.score]) for r in rows]
        report = classification_report(labels, scores, threshold=args.threshold)
        print(
            json.dumps(report, indent=2)
            if args.json
            else f"roc_auc={report['roc_auc']} pr_auc={report['pr_auc']} "
            f"f1={report['f1']} ece={report['ece']}"
        )
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
