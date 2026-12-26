#!/usr/bin/env bash
# Real SparkV1.2 weights with deterministic, disposable input. Uses one GPU.
set -euo pipefail
cd "$(dirname "$0")"
cargo build --locked --release --features cuda --bin pretrain
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
python3 - "$dir" <<'PY'
import array, random, sys
from pathlib import Path
assert sys.byteorder == "little"
rng = random.Random(12)
for name, windows in [("train", 4), ("val", 1)]:
    with (Path(sys.argv[1]) / (name + ".u16")).open("wb") as stream:
        array.array("H", (rng.randrange(16379) for _ in range(windows * 8192))).tofile(stream)
PY
cmd=(target/release/pretrain --gpu --gpu-device "${GPU:-0}"
     --checkpoint "$dir/model.rbw" --batch-size 1 --checkpoint-blocks 16
     --seq-len 8192 --val-tokens "$dir/val.u16" --eval-sequences 1)
train=("${cmd[@]}" --tokens "$dir/train.u16" --total-steps 1000
       --warmup-steps 50 --seed 2020 --log "$dir/log.csv")
"${train[@]}" --max-steps 2
"${train[@]}" --resume --max-steps 3
"${cmd[@]}" --eval-only
python3 - "$dir/log.csv" <<'PY'
import csv, math, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert [int(r["step"]) for r in rows] == [1, 2, 3], rows
assert all(math.isfinite(float(r[k])) for r in rows for k in ("lm_loss", "grad_norm"))
assert int(rows[-1]["tokens"]) == 24576
print("Single-GPU 8K save, resume and evaluation passed.")
PY
