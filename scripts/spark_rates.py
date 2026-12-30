"""Summarize Spark optimizer updates using only the Python standard library."""

import argparse
import csv
import math
from pathlib import Path


def summarize(paths, batch, through=None, first=1):
    """Read segments in resume order. A restart replaces the abandoned suffix."""
    updates = []
    for path in paths:
        with path.open(newline="") as stream:
            rows = csv.DictReader(stream)
            legacy = "tokens" in (rows.fieldnames or [])
            counter, speed = ("tokens", "tok_per_sec") if legacy else ("positions", "positions_s")
            if not {"step", counter, speed}.issubset(rows.fieldnames or []):
                raise ValueError(f"{path}: missing step, {counter} or {speed}")
            previous = None
            for row in rows:
                step = int(row["step"])
                if through is not None and step > through:
                    break
                if previous is None:
                    # train_mini resumes its counter at checkpoint_step * batch,
                    # even when the previous stage ended in a partial batch.
                    previous = (step - 1) * batch
                    if step < 1:
                        raise ValueError(f"{path}: invalid step {step}")
                    del updates[step - 1:]
                if step != len(updates) + 1:
                    raise ValueError(f"{path}: unexpected step {step}, expected {len(updates)+1}")
                total = int(row[counter])
                count = total - previous
                rate = float(row[speed])
                if not 0 < count <= batch or not math.isfinite(rate) or rate <= 0:
                    raise ValueError(f"{path}: invalid count or rate at step {step}")
                updates.append((count, count / rate))
                previous = total
    if not updates or (through is not None and len(updates) != through):
        raise ValueError(f"incomplete logs: found {len(updates)} updates, expected {through or 'at least one'}")
    if not 1 <= first <= len(updates):
        raise ValueError(f"invalid first update: {first}")
    updates = updates[first - 1:]
    positions = sum(n for n, _ in updates)
    seconds = math.fsum(t for _, t in updates)
    return len(updates), positions, seconds / 3600, positions / seconds


def snapshot(root):
    models = root / "models"
    data = root / "data"
    small = ["mini_mor", "night11/run/base", "day12/tail/base", "day12/fresh/base"]
    logs = [p for d in small for p in sorted((models / d).glob("train*.csv"))]
    yield "SparkV1 10M", logs, 4096, 556201, 1

    def resumes(folder):
        return sorted(folder.glob("*/from-*.csv"), key=lambda p: int(p.stem.split("-")[1]))

    initial = data / "spark50/quality21"
    continued = data / "spark50/check28"
    yield "SparkV1.1 50M", [
        initial / "dense-mor-memory/train.csv",
        *resumes(initial / "billion"),
        continued / "full/12500/from-0.csv",
        *resumes(continued / "recovery"),
    ], 4096, 494141, 1
    for name, run, end, first in [
        ("SparkV1.2 200M pilot", data / "spark200/dense-mor-246/run", 15000, 1),
        ("SparkV1.2 500M optimized", models / "spark500/run", 12968, 10113),
    ]:
        paths = sorted(run.glob("updates-from-*.csv"), key=lambda p: int(p.stem.split("-")[2]))
        yield name, paths, 16384, end, first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="RustingLLM root for the December 2026 snapshot")
    parser.add_argument("--batch", type=int, default=16384, help="input positions per full update")
    parser.add_argument("--through", type=int, help="require and stop at this update")
    parser.add_argument("logs", nargs="*", type=Path, help="CSV logs from step 1 in resume order")
    args = parser.parse_args()
    if args.archive and (args.logs or args.through is not None or args.batch != 16384):
        parser.error("--archive uses fixed logs, batch sizes and endpoints")
    if not args.archive and not args.logs:
        parser.error("provide CSV logs or --archive")
    runs = snapshot(args.archive) if args.archive else [("Run", args.logs, args.batch, args.through, 1)]
    print("| Pretraining run | Updates | Input positions | Update hours | Positions/s |")
    print("|---|---:|---:|---:|---:|")
    for name, paths, batch, end, first in runs:
        steps, count, hours, rate = summarize(paths, batch, end, first)
        print(f"| {name} | {steps:,} | {count:,} | {hours:.2f} | {rate:,.0f} |")


if __name__ == "__main__":
    main()
