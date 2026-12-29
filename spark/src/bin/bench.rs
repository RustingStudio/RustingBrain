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
        a.length != 8192 || a.gpu.devices.len() == 1,
        "8K needs one device"
    );
    let placements = a.gpu.placements()?;
    let first = a.gpu.first(a.length);
    println!(
        "windows {:?} on {:?}",
        [first, BATCH / a.length - first],
        a.gpu.devices
    );
    let (model, mut memory) = initial()?;
    let mut team = Team::new(
        model,
        &placements,
        a.gpu.transport == "nccl",
        Duration::from_secs(a.gpu.timeout),
    )?;
    let mut times = [0.; 4];
    for i in 0..a.warmup + a.steps {
        let start = Instant::now();
        let data = synthetic(i, a.length);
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
        "length={} measured={} ms={wall:.2} lookup_ms={lookup:.2} transfer_ms={transfer:.2} sync_ms={sync:.2} tok/s={:.1}",
        a.length,
        a.steps,
        BATCH as f64 * 1000. / wall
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
