"""Check synchronized framework logs and write trial-level measurements to stdout."""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path


def trials(path):
    parsed = []
    for line in path.read_text().splitlines():
        if not line.startswith("trial="):
            continue
        match = re.fullmatch(r"trial=(\d+) positions/s=(\S+) losses=(\[.*\])", line)
        if not match or int(match[1]) != len(parsed):
            raise ValueError(f"{path}: unexpected trial: {line}")
        rate, losses = float(match[2]), json.loads(match[3])
        if (
            len(losses) != 5
            or rate <= 0
            or not all(map(math.isfinite, [rate, *losses]))
        ):
            raise ValueError(f"{path}: invalid rate or losses")
        parsed.append((rate, losses))
    if len(parsed) != 6:
        raise ValueError(f"{path}: expected one warmup and five timed trials")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--dense", action="store_true", help="summarize the 98M dense fixture"
    )
    suite.add_argument(
        "--pytorch",
        action="store_true",
        help="compare eager and max-autotune on all fixtures",
    )
    parser.add_argument(
        "--before",
        action="store_true",
        help="include pre-optimization Rust logs (baseSIZE)",
    )
    args = parser.parse_args()
    sizes = (98,) if args.dense else (10, 50, 200, 500)
    backends = ("rust", "tf", "torch")
    if args.pytorch:
        sizes = (98, *sizes)
        backends = ("rust", "eager", "max")
    if args.before:
        backends = ("base", *backends)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "model_m",
            "backend",
            "trial",
            "positions_s",
            *[f"loss_{i}" for i in range(1, 6)],
        ]
    )
    for size in sizes:
        reference = trials(args.logs / f"rust{size}")
        for backend in backends:
            data = trials(args.logs / f"{backend}{size}")
            delta = max(
                abs(a - b)
                for (_, observed), (_, expected) in zip(data, reference)
                for a, b in zip(observed, expected)
            )
            median = statistics.median(rate for rate, _ in data[1:])
            print(
                f"{size}M {backend}: median {median:,.0f} positions/s, max absolute loss difference {delta:.6f}",
                file=sys.stderr,
            )
            for i, (rate, losses) in enumerate(data):
                writer.writerow([size, backend, i, rate if i else "", *losses])


if __name__ == "__main__":
    main()
