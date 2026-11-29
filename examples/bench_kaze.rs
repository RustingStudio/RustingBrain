//! Times the Kaze-T-v0.2 training step on the closest shape the library can
//! build today: attention in every layer where the target has Gated DeltaNet
//! and MLA. Later phases swap the mixers in and compare against this.
//!
//! `cargo run --release --features cuda --example bench_kaze -- <batch> <seq_len> [checkpoint_blocks]`
//!
//! Prints tokens per second, FLOP per token by the `docs/baseline.md` formula,
//! MFU against the RTX 3060's 25 TFLOP/s, and the peak device memory
//! `nvidia-smi` saw, the whole card included.

#[cfg(feature = "cuda")]
fn main() {
    use rusting_brain::{Optimizer, TransformerLm};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    let arg = |index: usize, default: usize| {
        std::env::args()
            .nth(index)
            .and_then(|a| a.parse().ok())
            .unwrap_or(default)
    };
    let (batch, seq, checkpointed) = (arg(1, 4), arg(2, 2048), arg(3, 0));
    let (vocab, d_model, layers) = (49_152, 1024, 16);

    // Peak memory, polled: cudarc has no high-water mark of its own.
    let peak = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let poller = {
        let (peak, done) = (peak.clone(), done.clone());
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                if let Ok(output) = std::process::Command::new("nvidia-smi")
                    .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                    .output()
                    && let Ok(mib) = String::from_utf8_lossy(&output.stdout).trim().parse()
                {
                    peak.fetch_max(mib, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        })
    };

    let builder = TransformerLm::builder()
        .vocab_size(vocab)
        .d_model(d_model)
        .n_layers(layers)
        .heads(16, 4, 64)
        .d_ff(4096)
        .moe_d_ff(640)
        .experts(16, 4)
        .moe_layers(3..layers)
        .max_seq_len(seq.max(256))
        .checkpoint(0..checkpointed)
        .optimizer(Optimizer::adam(1e-4))
        .seed(7);
    let counts = builder.parameter_counts();
    let label = format!("{batch}x{seq} ckpt{checkpointed}");
    let mut model = builder.build().unwrap();
    if let Err(error) = model.to_cuda(0, 11_000) {
        return println!("{label}: to_cuda failed: {error}");
    }
    model.set_8bit_optimizer_state(true).unwrap();

    // Ids over the whole vocabulary, so the router spreads tokens the way
    // real text does instead of sending them all to a few experts.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let tokens: Vec<Vec<u32>> = (0..batch)
        .map(|_| {
            (0..seq)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % vocab as u64) as u32
                })
                .collect()
        })
        .collect();

    for _ in 0..5 {
        if let Err(error) = model.train_step(&tokens) {
            done.store(true, Ordering::Relaxed);
            return println!("{label}: step failed: {error}");
        }
    }
    let steps = 20;
    let start = Instant::now();
    for _ in 0..steps {
        model.train_step(&tokens).unwrap();
    }
    let rate = (batch * seq * steps) as f64 / start.elapsed().as_secs_f64();
    done.store(true, Ordering::Relaxed);
    poller.join().unwrap();

    let flops = 6.0 * counts.active as f64 + 12.0 * (layers * seq * d_model) as f64;
    println!(
        "{label}: {:.1}M total, {:.1}M active, {rate:.0} tok/s, {:.2} GFLOP/token, {:.1}% MFU, peak {} MiB",
        counts.total as f64 / 1e6,
        counts.active as f64 / 1e6,
        flops / 1e9,
        100.0 * rate * flops / 25e12,
        peak.load(Ordering::Relaxed),
    );
}

#[cfg(not(feature = "cuda"))]
fn main() {
    println!("rebuild with --features cuda");
}
