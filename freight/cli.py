"""Command line: python -m freight <command> [options]."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from freight import config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m freight", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR, help="folder holding the four provided CSVs")
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("eda", help="exploratory figures and the evidence behind each cleaning rule")
    args = parser.parse_args(argv)

    if args.command == "eda":
        from freight import eda
        summary = eda.run(args.data_dir, args.reports_dir / "figures", args.reports_dir / "eda_summary.json")
        print(json.dumps(summary, indent=2, default=str))
