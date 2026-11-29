# Training throughput baseline

Measured with `examples/sweep_arch.rs`, one configuration per process, on an
otherwise idle RTX 3060 12 GB (desktop applications holding 1258 MiB).

## Regression check

`scripts/bench_check.sh` compares the best tokens/s of five runs against these
rows and fails below 97%. Measured on the idle RTX 3060
(train step) and the Ryzen 5 7600X (decode, CPU). One run spreads about 3.5% on
both. `bench_decode` is sensitive to anything else on the CPU: with one
parallel `rustc` it measured 1464-2088 tokens/s, so run it on a quiet machine.
Re-record with `scripts/bench_check.sh --record` after a change that is meant
to move these numbers.

| Benchmark | Best tokens/s |
|---|---|
| bench_train_step 4 1024 cuda | 52890 |
| bench_decode 512 128 | 2434 |

## Throughput

FLOPs per token counts the parameter term and the attention term:

```
FLOPs/token = 6 * active_params + 12 * n_layers * seq_len * d_model
MFU         = tok/s * FLOPs/token / 25e12     (RTX 3060 bf16 peak, fp32 accumulate)
```

| Configuration | Total | Active | tok/s | TFLOPS | MFU | Days for 50B |
|---|---|---|---|---|---|---|
| v32000 d512 L8 16x512 moe | 55.2M | 35.7M | 36302 | 8.69 | 34.8% | 15.9 |
| v16384 d512 L8 16x512 moe | 47.2M | 27.7M | 40115 | 7.68 | 30.7% | 14.4 |
| v16384 d512 L8 16x512 dense | 30.9M | 30.9M | 43704 | 9.21 | 36.8% | 13.2 |
| v16384 d512 L8 32x512 dense | 30.9M | 30.9M | 43952 | 9.26 | 37.0% | 13.2 |
| v16384 d512 L8 16x1024 dense | 30.9M | 30.9M | 34089 | 8.03 | 32.1% | 17.0 |
| v16384 d512 L12 16x512 dense | 42.2M | 42.2M | 29189 | 8.49 | 34.0% | 19.8 |
| v16384 d768 L12 16x512 dense | 88.7M | 88.7M | 15620 | 9.20 | 36.8% | 37.0 |
| v32000 d512 L8 128x128 moe | 55.2M | 35.7M | 39988 | 7.87 | 31.5% | 14.5 |

Contended figures for the same configurations ran at 16989, 18651, 21295 and
14453 tok/s: **the clean card is 2.14x faster**, and nothing else in this
repository changed between the two sets.

## Kaze-T v0.1 shape (253.3M dense)

Measured 2026-11-29 at version 5.1.0 with
`sweep_arch 49152 1024 18 <batch> <seq> 0 8 2 <checkpointed> <adam8>`: 18
layers, `d_model` 1024, GQA 16/4 heads, SwiGLU 2,816, BF16 activations. Peak
is the whole card, about 900 MiB of desktop included. One run each, on a card
no other process was computing on.

| Batch x sequence | Adam state | Checkpointed blocks | tok/s | MFU | Peak |
|---|---|---|---|---|---|
| 4 x 1024 | FP32 | 0 | 10694 | 74.7% | 9017 MiB |
| 8 x 1024 | 8-bit | 0 | 10625 | 74.2% | 11129 MiB |
| 2 x 2048 | FP32 | 0 | 9777 | 77.1% | 9017 MiB |
| 2 x 2048 | 8-bit | 0 | 9856 | 77.8% | 7705 MiB |
| 4 x 2048 | 8-bit | 0 | 10394 | 82.0% | 11129 MiB |
| 4 x 2048 | 8-bit | 6 | 9560 | 75.4% | 9417 MiB |
| 4 x 2048 | 8-bit | 12 | 8910 | 70.3% | 7751 MiB |
| 4 x 2048 | 8-bit | 18 | 8039 | 63.4% | 5985 MiB |
| 1 x 4096 | 8-bit | 0 | 8272 | 80.3% | 7705 MiB |
| 2 x 4096 | 8-bit | 18 | 7006 | 68.0% | 5981 MiB |

4 x 2048 and 8 x 1024 with FP32 Adam state and no checkpointing run out of
memory. 8-bit state costs no throughput. Each checkpointed block costs about
1.3% of throughput and frees about 290 MiB at 4 x 2048, so checkpointing is
for a shape that fits no other way: 2 x 2048 with twice the accumulation
gives the same gradient as 4 x 2048 at 94% of its speed and 3.4 GiB less.

## Peak VRAM

| Configuration | Peak (including 1258 MiB desktop) |
|---|---|
| v16384 d512 L8 32x512 dense | 6779 MiB |
| v16384 d512 L8 16x1024 dense | 7355 MiB |

No configuration in the sweep ran out of memory, including the three that
did under contention (batch 24, 12 layers, seq 1024 at batch 16). The 12 GB
card has roughly 4.5 GB of headroom at the largest shape measured.

The dated measurements behind each change are in
[measurements.md](measurements.md).
