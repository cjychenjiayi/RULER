"""Run the main baselines and collect one row per completed benchmark."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from run import ROOT, RUNNERS
from ruler_core.methods.baselines import TRADITIONAL
from verify import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithms", nargs="+", choices=RUNNERS, default=list(RUNNERS))
    parser.add_argument("--methods", nargs="+", choices=(*TRADITIONAL, "point_llm"),
                        default=TRADITIONAL, help="Default: all nine traditional methods")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Number of cases per panel (default: all)")
    parser.add_argument("--port", type=int, choices=range(18160, 18164), default=18163)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)
    fields = ["algorithm", "method", "count", "mean_gap_percent"]
    with (args.output / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for alg in dict.fromkeys(args.algorithms):
            for method in dict.fromkeys(args.methods):
                out = args.output / alg / method
                # Isolate optimizer state and model settings between methods.
                cmd = [sys.executable, str(ROOT / "run.py"), alg, "--method", method,
                       "--output", str(out), "--port", str(args.port)]
                if args.limit is not None:
                    cmd.extend(["--limit", str(args.limit)])
                subprocess.run(cmd, check=True, env={**os.environ, "PYTHONHASHSEED": "0"})
                check(out)
                writer.writerow(json.loads((out / "summary.json").read_text()))
                stream.flush()


if __name__ == "__main__":
    main()
