//! Disposable synthetic updates. Never opens private packs or writes a checkpoint.
use anyhow::{Result, ensure};
use clap::Parser;
use spark_training::{parallel::Team, run::*};
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    gpu: Devices,
    #[arg(long)]
    length: usize,
    /// Optional two-window 8K test. The training curriculum stays at 8192.
    #[arg(long, default_value_t = BATCH)]
    positions: usize,
    /// Estimate a whole-window split during warmup, freeze it for timing.
    #[arg(long)]
    adaptive: bool,
    #[arg(long, default_value_t = 30)]
    steps: usize,
    #[arg(long, default_value_t = 3)]
    warmup: usize,
}

fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        matches!(a.length, 2048 | 4096 | 8192) && a.steps > 0 && a.steps <= 1000 && a.warmup <= 100,
        "invalid length or benchmark duration"
    );
    ensure!(
        a.positions == BATCH || (a.positions == 2 * BATCH && a.length == 8192),
        "only the two-window 8K comparison permits 16384 positions"
    );
    let windows = a.positions / a.length;
    ensure!(
        windows >= a.gpu.devices.len(),
        "8K dual requires --positions 16384"
    );
    ensure!(
        !a.adaptive || (a.gpu.devices.len() == 2 && a.warmup > 0),
        "adaptive tuning requires two devices and warmup"
    );
    let placements = a.gpu.placements()?;
    let mut first = if placements.len() == 1 {
        windows
    } else {
        a.gpu.first(a.length)
    };
    println!(
        "windows {:?} on {:?}",
        [first, windows - first],
        a.gpu.devices
    );
    let (model, mut memory) = initial()?;
    let mut team = Team::with_transport(
        model,
        &placements,
        &a.gpu.transport,
        Duration::from_secs(a.gpu.timeout),
    )?;
    let mut times = [0.; 4];
    for i in 0..a.warmup + a.steps {
        let start = Instant::now();
        let mut data = synthetic(i, a.length);
        if a.positions == 2 * BATCH {
            data.extend(synthetic(i ^ (1 << 20), a.length));
        }
        let r = team.update(&mut memory, &data, first, rate(i), 1.)?;
        let elapsed = start.elapsed().as_secs_f64();
        if i >= a.warmup {
            for (dst, v) in times.iter_mut().zip([
                elapsed,
                r.lookup.as_secs_f64(),
                r.transfer.as_secs_f64(),
                r.sync.as_secs_f64(),
            ]) {
                *dst += v;
            }
        }
        println!(
            "trial={} warmup={} first={first} seconds={elapsed:.7} compute0_s={:.7} compute1_s={:.7} transfer_s={:.7} sync_s={:.7} optimizer_s={:.7} loss={:.8} norm={:.8}",
            i + 1,
            i < a.warmup,
            r.compute[0].as_secs_f64(),
            r.compute[1].as_secs_f64(),
            r.transfer.as_secs_f64(),
            r.sync.as_secs_f64(),
            r.optimizer.as_secs_f64(),
            r.loss,
            r.norm
        );
        if a.adaptive && i < a.warmup {
            first = rusting_brain::multi_gpu::balanced_split(windows, first, r.compute);
        }
        if i < 3 || i % 10 == 9 || i + 1 == a.warmup + a.steps {
            println!(
                "step={} predicted={:?} loss={:.7} norm={:.7} tau={:.8} count={} wall={elapsed:.3}s",
                i + 1,
                r.predicted,
                r.loss,
                r.norm,
                r.threshold,
                r.updates
            );
        }
    }
    let [wall, lookup, transfer, sync] = times.map(|s| s * 1000. / a.steps as f64);
    println!(
        "length={} positions={} measured={} ms={wall:.2} lookup_ms={lookup:.2} transfer_ms={transfer:.2} sync_ms={sync:.2} tok/s={:.1}",
        a.length,
        a.positions,
        a.steps,
        a.positions as f64 * 1000. / wall
    );
    #[cfg(feature = "cuda")]
    for id in a.gpu.devices {
        println!(
            "GPU {id} peak_pool_MiB={}",
            rusting_brain::multi_gpu::peak_reserved_bytes(id)? >> 20
        );
    }
    Ok(())
}
