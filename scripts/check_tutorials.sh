#!/usr/bin/env bash
# Compile the standalone course files as downstream Rust 2024 binaries.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target
project=$(mktemp -d target/tutorials.XXXXXX)
trap 'rm -r -- "$project"' EXIT
mkdir -p "$project/src/bin"
cp tutorials/code/*.rs "$project/src/bin/"
cp -r tutorials/code/10_full_project/src "$project/src/bin/churn"
cp Cargo.lock "$project/"
cat > "$project/Cargo.toml" <<'TOML'
[package]
name = "tutorial-check"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
rusting_brain = { path = "../..", features = ["cuda", "onnx", "images"] }
rand = "0.8"
TOML
cargo check --manifest-path "$project/Cargo.toml" --bins --target-dir "${CARGO_TARGET_DIR:-target}"
