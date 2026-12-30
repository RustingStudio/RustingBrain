# Contributing to RustingBrain

The library needs Rust 1.88 or newer. Use stable Rust with rustfmt and
Clippy for development. Run these checks from the repository root.

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

For changes to the [Spark trainer](spark/README.md), tutorials or
benchmark reports, run the relevant checks too.

```sh
cargo fmt --manifest-path spark/Cargo.toml --all -- --check
cargo test --locked --manifest-path spark/Cargo.toml --features cuda --lib --bins
bash scripts/check_tutorials.sh
python3 -B scripts/test_spark_rates.py
```

The Spark tests include a large CPU model and can take several minutes.
For hardware testing, follow the [CUDA setup guide](INSTALL_CUDA.md)
and run `RUSTING_BRAIN_REQUIRE_CUDA=1 cargo test --features cuda`.
Some tests need external weights or datasets. Keep local models under
`models/`, datasets under `data/` and optional reference files under
`tests/fixtures/yolo/` or `tests/fixtures/wan/`.

In a pull request, describe the change and which checks you ran.
For a performance result, include the commit, command, hardware,
precision, batch size, sequence length and timing window. The
[Spark comparison](spark/FRAMEWORKS.md) shows how to report repeated runs.
