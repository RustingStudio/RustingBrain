# Training Spark on one RTX 3060

RustingStudio trained these models with RustingBrain on a 12 GB RTX 3060.
The figures below come from RustingLLM pretraining logs through 30 December
2026. The first three rows cover complete pretraining runs. The 500M row
covers updates 10,113–12,968 of an ongoing run with the optimized 12 GB
configuration.

| Pretraining run | Updates | Input positions | Update hours | Positions/s |
|---|---:|---:|---:|---:|
| SparkV1 10M | 556,201 | 2,278,192,640 | 13.45 | 47,063 |
| SparkV1.1 50M | 494,141 | 2,024,001,536 | 27.09 | 20,751 |
| SparkV1.2 200M pilot | 15,000 | 245,760,000 | 10.68 | 6,392 |
| SparkV1.2 500M optimized | 2,856 | 46,792,704 | 4.19 | 3,105 |

One position is one input token, counted once even when the router sends it
through a block twice or an auxiliary head predicts another token. The logs
report rounded rates. We estimate seconds for each update as its actual
position count divided by its logged rate, then divide total positions by
total seconds. This gives slower updates their full weight.

**Budgeting a run.** Update hours exclude validation, saves, downtime, data
preparation and post-training. The 200M pilot took **11 h 03 min** including
saves and evaluation, or **6,176 positions/s** end to end. For the 50M
release, chat and ranking added about 14 minutes of updates, bringing the
total to 27.3 hours.

For a comparison with TensorFlow and PyTorch using the same inputs and
initial weights, see the [Spark framework benchmark](../spark/FRAMEWORKS.md).
It fixes the number of passes per token and uses SGD for all three frameworks.

## What each run measured

Model names refer to the transformer core. Each model also learns a separate
table of values indexed by short token sequences. The training recipes,
window lengths and active weights differ, so these rows describe individual
runs and cannot isolate the cost of increasing parameter count.

| Model | Core parameters | Lookup values | Positions per full update | Training setup |
|---|---:|---:|---:|---|
| [SparkV1 10M](https://huggingface.co/rusting-studio/SparkV1-10M-A7M) | 9.21M | 16.79M | 4,096 | Four stages with 512-token windows, sparse experts and shared blocks |
| [SparkV1.1 50M](https://huggingface.co/rusting-studio/SparkV1.1-50M) | 50.02M | 30.01M | 4,096 | Initial and continued pretraining with routed repeats |
| 200M pilot | 199.42M | 60.01M | 16,384 | 512–8,192 tokens, mixed precision, FP32 AdamW state |
| 500M snapshot | 496.79M | 300.00M | 16,384 | 2,048–8,192 tokens, mixed precision, 8-bit AdamW state |

The 50M run used 13.78 update hours for the first billion positions and
13.31 for the next 1.024 billion. Mean validation loss across education,
nonfiction and stories fell from 4.036 to 2.849 over pretraining.

## 200M pilot · cost of a second pass

In a separate experiment, three models started from scratch on the same
8,192,000 positions in the same order. Mixture of Recursions (MoR) lets the
router repeat four shared blocks for selected tokens. Multi-token prediction
(MTP) adds a training objective for the token after the next one.

| Configuration | Positions/s | Tokens routed twice | Validation loss |
|---|---:|---:|---:|
| Single pass | 9,163 | 0% | 5.17278 |
| MoR | 7,520 | 54.9% | 5.16855 |
| MoR + MTP | 6,835 | 58.8% | 5.16164 |

Timing covers updates 11–1,000. Loss is mean next-token negative log
likelihood in nats on 128 held-out windows after update 1,000. Single pass
finished fastest. The lowest loss came from MoR + MTP, a difference of
0.01114 nats at equal input count. The longer 245.76M-position pilot used
MoR with MTP disabled and a different schedule and data mix.

## 500M snapshot · throughput and validation

The optimized trainer sustained **3,105 positions/s** over 2,856 updates
across the 2K, 4K and 8K streams. Grouping similarly sized document
fragments lets the GPU process more sequences together while keeping each
document's attention and targets separate.

| Updates | Execution | Positions/s |
|---|---|---:|
| 1–8,887 | Serial | 1,808 |
| 8,888–10,112 | Grouped | 2,742 |
| 10,113–12,968 | Local build tuned for 12 GB | 3,105 |

These intervals used different batches. For a controlled comparison, we
replayed the same five updates from checkpoint 8,887, covering 81,920
positions in the 2,048-token stream. Serial execution took 192 GPU batches
at 1,753 positions/s. Grouping took 74 at 2,604 positions/s, **49% faster**.
The later local build also changed activation checkpointing and GPU kernels.

Validation used the same 32 windows per source at each checkpoint, taking
the first 2,048 tokens of each window. Loss fell on all six sources. Read
down each column to track learning. The sources differ in tokenization and
difficulty.

| Update | English web | German Wikipedia | Rust | English Wikipedia | German web | Books |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 5.3528 | 3.9272 | 4.5498 | 5.3269 | 3.9529 | 5.0236 |
| 3,000 | 4.0755 | 2.7712 | 2.5197 | 3.9099 | 2.9121 | 4.0325 |
| 6,000 | 3.6927 | 2.4503 | 2.0850 | 3.5431 | 2.6122 | 3.7606 |
| 9,000 | 3.5324 | 2.3292 | 1.8728 | 3.3814 | 2.5021 | 3.6282 |
| 12,000 | 3.4285 | 2.2611 | 1.8165 | 3.2843 | 2.4253 | 3.5302 |

## Run a benchmark

The [SparkTraining recipes](https://github.com/RustingStudio/SparkTraining)
include small fixtures and tokenizers for the released 10M and 50M models.
The [SparkV1.2 trainers](https://github.com/RustingStudio/RustingBrain/tree/main/spark)
on RustingBrain's main branch include a 200M smoke test and a synthetic
500M benchmark. The original corpora and optimizer checkpoints stay private.

To summarize your own training logs, pass the CSV files in resume order,
starting at update 1. The [reporting script](../scripts/spark_rates.py)
uses only Python 3's standard library. The following example assumes a
16,384-position batch and a restart at step 500.

```bash
python3 scripts/spark_rates.py --batch 16384 run/updates-from-0-*.csv run/updates-from-500-*.csv
python3 -B scripts/test_spark_rates.py
```

The script reads `step,positions,positions_s` or the older
`step,tokens,tok_per_sec` columns. A resumed segment replaces earlier
results from its first step onward. Use `--through N` to require a complete
prefix ending at update N. For each new segment the starting counter is
the checkpoint step times the full batch size, matching the original
trainer's handling of partial batches.

Maintainers with the RustingLLM archive can regenerate the first table with
`python3 scripts/spark_rates.py --archive ../RustingLLM`. The 10M stages
follow the pretraining ledger in `training/KAZE_COMPUTE.md`. The 50M
segments follow `scripts/release43/compute.py`. The pilot comparison and
wall time come from `training/spark200/pilot/README.md` and
`training/spark200/long/RESULTS.md`. The 500M measurements use
`models/spark500/run/updates-from-*.csv` and `validation-*.csv`.
