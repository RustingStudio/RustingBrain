"""Arithmetic model for grouped Spark 500M SPARK_STEP_PROFILE logs.

Counts the dense GEMMs, the SM120 three-term TF32 recurrence and full
causal BF16 FlashAttention tiles (including the repeated backward scores).
Inputs/s assumes a single stream and the supplied per-precision rates.
See spark/THROUGHPUT_5060TI.md for the model assumptions and references.
"""

import argparse
from collections import Counter
import math
from pathlib import Path


def mma(m, n, k):
    """Three m16n8k8 tensor operations per tile, two FLOPs per FMA."""
    return 3 * 2 * math.ceil(m / 16) * 16 * math.ceil(n / 8) * 8 * math.ceil(k / 8) * 8


def recurrence(width, backward, cached_tail=False, saved_dd=False):
    """One sequence and one head. K=64, V=128 and chunk size 64."""
    c, d, v = 64, 64, 128
    total = 0
    for start in range(0, width, c):
        r = min(c, width - start)
        if not backward:
            # Prepare [Q,K] K^T, U and W, then scan D, O and S.
            total += mma(2*c, c, d) + mma(c, v, r) + mma(c, d, r)
            total += mma(r, v, d) + mma(r, v, d+r) + mma(v, d, r)
            continue
        # dD is needed in every chunk. Older profiles computed it twice
        # outside chunk zero, once in each backward kernel.
        if start:
            total += mma(v, d, 2*r)
            if not saved_dd:
                total += mma(r, v, d+r)
        total += mma(r, v, d+r)
        # N, D, dP, dM, dGamma, the RHS for dW, two solves, dN, dQ, dK.
        total += sum([
            mma(r, c, d), mma(r, v, d), mma(r, d, v), mma(r, c, v),
            mma(r, v, d), mma(r, d, v), mma(r, d, r), mma(r, v, r),
            mma(r, c, d+v), mma(r, d, v+r), mma(r, d, 2*r),
        ])
        if r < c and not cached_tail:
            total += mma(r, r, d)  # Older SM120 tails reconstructed Q K^T.
    return total


def attention(width, dim, backward):
    blocks = math.ceil(width / 64)
    causal_pairs = blocks * (blocks + 1) // 2
    # Forward QK, PV. Backward QK and dP twice, dQ, dK and dV once.
    return causal_pairs * 64 * 64 * dim * 2 * (7 if backward else 2)


def work(lines, sections=None):
    totals = Counter()
    seen = set()
    logical = 0
    layouts = Counter()
    # Older logs predate the optional layout header and always contain GDN.
    architecture = "Spark"
    gqa_heads = {"Gqa16": 24, "Gqa12": 32, "Gqa10": 40}
    for line in lines:
        if line.startswith("architecture="):
            name = line.split()[0].split("=", 1)[1]
            if name not in ("Spark", "Hybrid12", *gqa_heads) or (seen and architecture != name):
                raise ValueError(f"unexpected architecture header {name}")
            architecture = name
            continue
        if not line.startswith(("gemm_work ", "tile_work ")):
            continue
        tag, *items = line.split()
        record = dict(item.split("=", 1) for item in items)
        seen.add(record["step"])
        if tag == "gemm_work":
            kind = record["type"]
            if kind not in {"bf16", "bf16_cast", "fp8", "fp8_bf16_out"}:
                raise ValueError(f"unmodeled product type {kind}")
            totals[kind] += int(record["flops"])
            if sections is not None:
                section = record.get("section")
                if section not in ("ffn", "gdn", "other"):
                    raise ValueError("section analysis needs a profile with GEMM sections")
                sections.setdefault(section, Counter())[kind] += int(record["flops"])
            logical += int(record["logical_bytes"])
        else:
            width, heads, dim, count = [int(record[k]) for k in
                                        ("width", "heads", "dim", "sequences")]
            phase = record["phase"]
            saved_dd = phase == "gdn_chunk_bwd_saved_dd"
            cached = saved_dd or phase == "gdn_chunk_bwd_cached"
            if cached:
                phase = "gdn_chunk_bwd"
            layouts[(phase, width, heads, dim)] += count
            if phase in ("gdn_prepare", "gdn_chunk_bwd"):
                if architecture in gqa_heads or heads != (16 if architecture == "Hybrid12" else 10) or dim != 64:
                    raise ValueError("expected Spark 500M GDN layout")
                f = recurrence(width, phase == "gdn_chunk_bwd", cached_tail=cached, saved_dd=saved_dd)
                section = "gdn"
            elif phase in ("flash_fwd", "flash_bwd"):
                if architecture != "Spark" and (heads != gqa_heads.get(architecture, 32) or dim != 64):
                    raise ValueError(f"unexpected attention shape for {architecture}")
                f = attention(width, dim, phase == "flash_bwd")
                section = "other"
            else:
                raise ValueError(f"unknown phase {phase}")
            totals[phase] += count * heads * f
            if sections is not None:
                sections.setdefault(section, Counter())[phase] += count * heads * f
    required = {"flash_fwd", "flash_bwd"}
    if architecture not in gqa_heads:
        required.update(("gdn_prepare", "gdn_chunk_bwd"))
    if len(seen) != 1 or not required <= totals.keys():
        raise ValueError("expected exactly one full Spark 500M profile")
    for (phase, width, heads, dim), count in layouts.items():
        opposite = {
            "gdn_prepare": "gdn_chunk_bwd", "gdn_chunk_bwd": "gdn_prepare",
            "flash_fwd": "flash_bwd", "flash_bwd": "flash_fwd",
        }[phase]
        if layouts[(opposite, width, heads, dim)] != count:
            raise ValueError(f"unmatched backward and forward shapes for {phase}")
    if logical == 0:
        raise ValueError("missing GEMM counts")
    return totals, logical


def estimate(totals, rates):
    seconds = 0
    for label, amount in totals.items():
        precision = "fp8" if label.startswith("fp8") else "tf32" if label.startswith("gdn") else "bf16"
        seconds += amount / (rates[precision] * 1e12)
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="one 16,384-input update per file")
    parser.add_argument("--mhz", default=2570, type=float, help="SM clock for 36 SMs")
    parser.add_argument("--target", default=10000, type=float, help="input positions/s for target_share")
    parser.add_argument("--plain", action="store_true", help="model FP8 with 1024 FLOPs/SM clock instead of 2048")
    parser.add_argument("--sections", action="store_true",
                        help="attribute the arithmetic floor to FFN, GDN and the rest of the model")
    parser.add_argument("--rates", nargs=3, type=float, metavar=("FP8", "BF16", "TF32"),
                        help="replace nominal TFLOPS by measured GEMM rates for a scenario")
    args = parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("target must be positive and finite")
    totals = Counter()
    sections = {} if args.sections else None
    logical = 0
    steps = len(args.logs)
    for path in args.logs:
        step, size = work(path.read_text(encoding="utf-8").splitlines(), sections)
        totals.update(step)
        logical += size
    if args.rates and args.plain:
        parser.error("--rates overrides format-specific assumptions, omit --plain")
    peaks = args.rates or [args.mhz * 36 * n / 1e6 for n in (1024 if args.plain else 2048, 512, 256)]
    if not all(math.isfinite(x) and x > 0 for x in peaks):
        parser.error("rates and clock must be positive and finite")
    rates = dict(zip(("fp8", "bf16", "tf32"), peaks))
    print("rates_TFLOPS", rates, "steps", steps)
    for k in sorted(totals):
        print(f"{k} FLOPs={totals[k]} ideal_ms_per_step={estimate({k: totals[k]}, rates)*1000/steps:.3f}")
    seconds = estimate(totals, rates) / steps
    if sections is not None:
        for section, counts in sorted(sections.items()):
            cost_ms = 1000 * estimate(counts, rates) / steps
            print(f"section={section} TFLOP_per_step={sum(counts.values())/steps/1e12:.5f} ideal_ms_per_step={cost_ms:.3f}")
    print(f"total_TFLOP={sum(totals.values())/1e12:.5f} logical_GEMM_GB={logical/1e9:.4f}")
    print(f"compute_ms_per_step={1000*seconds:.3f} inputs_s={16384/seconds:.1f} target_share={seconds*args.target/16384:.2%}")


if __name__ == "__main__":
    main()
