//! Fixed SparkV1.2 curriculum and a disposable four-update transition test.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use rusting_brain::{NgramMemory, TokenBatch};
use spark_training::{
    architecture::spark12,
    generation::{self, Run},
    parallel::Team,
    plan::{self, Slice},
    run::*,
    tokens::TokenFile,
    training::gather_memory,
};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    gpu: Devices,
    /// Directory containing packs/, dev/ and tokenizer.json.
    #[arg(long, conflicts_with = "synthetic")]
    data: Option<PathBuf>,
    /// Exercise 2K, 4K, 8K, then 2K with deterministic synthetic data.
    #[arg(long)]
    synthetic: bool,
    #[arg(long,requires="data",conflicts_with_all=["dry_run","resume","eval_only"])]
    verify_only: bool,
    /// Print placement, half-open positions and work without allocating a model.
    #[arg(long)]
    dry_run: bool,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    resume: bool,
    /// Read only the newest generation and held-out examples.
    #[arg(long,conflicts_with_all=["resume","dry_run","max_steps"])]
    eval_only: bool,
    /// Absolute global step limit including previously completed steps.
    #[arg(long)]
    max_steps: Option<usize>,
    #[arg(long, default_value_t = 500)]
    checkpoint_every: usize,
    /// Override activation checkpoint count for the primary at 8K.
    #[arg(long, default_value_t = 16)]
    long_blocks: usize,
    /// Windows per microbatch at 4K on a single GPU. Dual 4K always uses 1+1.
    #[arg(long, default_value_t = 1)]
    micro_4k: usize,
    #[arg(long, default_value_t = 1)]
    eval_windows: usize,
}

fn synthetic_plan() -> Vec<Slice> {
    [2048, 4096, 8192, 2048]
        .into_iter()
        .enumerate()
        .map(|(i, length)| Slice {
            input: format!("synthetic-{i}"),
            length,
            start_position: 0,
            end_exclusive: BATCH,
            updates: 1,
            step_before: i,
            step_after: i + 1,
        })
        .collect()
}

fn evaluate(team: &Team, memory: &NgramMemory, data: Option<&Path>, count: usize) -> Result<()> {
    let mut total = 0.;
    let mut predicted = 0;
    let mut score = |ids: Vec<u32>| -> Result<()> {
        let batch = TokenBatch::new(&[ids])?;
        let n = batch.predicted();
        let (_, values) = gather_memory(memory, &batch);
        let loss = team.evaluate(batch, values)?;
        ensure!(loss.is_finite(), "nonfinite evaluation loss");
        total += loss as f64 * n as f64;
        predicted += n;
        Ok(())
    };
    if let Some(root) = data {
        for name in plan::expected().keys().filter(|n| n.starts_with("dev/")) {
            let length = name
                .trim_end_matches(".u16")
                .rsplit('_')
                .next()
                .unwrap()
                .parse()?;
            let file = TokenFile::open(root.join(name))?;
            for i in 0..count.min(file.sequences(length)) {
                let mut ids = Vec::new();
                file.sequence(i, length, &mut ids);
                score(ids)?;
            }
        }
    } else {
        for i in 0..count {
            score(synthetic(TOTAL + i, 2048).remove(0))?;
        }
    }
    ensure!(predicted > 0, "no validation targets");
    println!(
        "validation predicted={predicted} mean_loss={:.7}",
        total / predicted as f64
    );
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse();
    let slices = if a.synthetic {
        synthetic_plan()
    } else {
        plan::plan()?
    };
    let inputs = if let Some(root) = &a.data {
        plan::verify(root, &slices)?
    } else if a.synthetic {
        plan::Hashes::new()
    } else {
        ensure!(a.dry_run, "supply --data or --synthetic");
        plan::expected()
    };
    if a.verify_only {
        return Ok(());
    }
    let run = Run::new(spark12(), inputs, slices);
    let placements = a.gpu.placements()?;
    ensure!(
        a.long_blocks <= 16
            && a.checkpoint_every > 0
            && a.eval_windows > 0
            && (1..=if placements.len() == 1 { 2 } else { 1 }).contains(&a.micro_4k),
        "invalid checkpoint/evaluation settings"
    );
    let end = run.slices.last().unwrap().step_after;
    let stop = a.max_steps.unwrap_or(end);
    ensure!((1..=end).contains(&stop), "invalid absolute --max-steps");
    let output = a.output.as_deref();
    let start = if a.resume || a.eval_only {
        generation::latest(output.context("need --output")?)?.context("no checkpoint to resume")?
    } else {
        0
    };
    ensure!(start <= stop, "limit precedes resume step");
    if !a.eval_only {
        for (i, s) in run
            .slices
            .iter()
            .enumerate()
            .filter(|(_, s)| s.step_before < stop && s.step_after > start)
        {
            let first = a.gpu.first(s.length);
            let n = BATCH / s.length;
            let lo = s.step_before.max(start);
            let hi = s.step_after.min(stop);
            let other = if n > first {
                format!("GPU {} x{}", a.gpu.devices[1], n - first)
            } else {
                "single worker".into()
            };
            let blocks = if s.length == 8192 {
                a.long_blocks
            } else {
                placements[0].blocks
            };
            let micro = match s.length {
                8192 => 1,
                4096 => a.micro_4k,
                _ => placements[0].micro.min(first),
            };
            println!(
                "slice={i} {} positions=[{},{}) shuffled_windows=[{},{}) steps=({lo},{hi}] length={} GPU {} x{first} micro={micro} blocks={blocks}, {other}, predicted/update={}",
                s.input,
                s.start_position,
                s.end_exclusive,
                (lo - s.step_before) * n,
                (hi - s.step_before) * n,
                s.length,
                a.gpu.devices[0],
                BATCH - n
            );
        }
    }
    if a.dry_run {
        return Ok(());
    }
    let output = output.context("need --output")?;
    let (model, mut memory) = if a.resume || a.eval_only {
        let (m, mem, next) = generation::load(output, &run)?;
        ensure!(next.step == start, "checkpoint changed during load");
        (m, mem)
    } else {
        ensure!(
            generation::latest(output)?.is_none(),
            "use --resume or another output directory"
        );
        initial()?
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    let signal = cancelled.clone();
    ctrlc::set_handler(move || signal.store(true, Ordering::Release))?;
    let mut team = Team::with_transport(
        model,
        if a.eval_only {
            &placements[..1]
        } else {
            &placements
        },
        if a.eval_only {
            "host"
        } else {
            &a.gpu.transport
        },
        Duration::from_secs(a.gpu.timeout),
    )?;
    if a.eval_only {
        println!("read-only evaluation on GPU {}", a.gpu.devices[0]);
        return evaluate(&team, &memory, a.data.as_deref(), a.eval_windows);
    }
    let mut saved = start;
    for (index, s) in run.slices.iter().enumerate() {
        if team.step() >= s.step_after {
            continue;
        }
        if team.step() >= stop {
            break;
        }
        let n = BATCH / s.length;
        let next = plan::cursor(&run.slices, team.step())?;
        let file = a
            .data
            .as_ref()
            .map(|root| {
                TokenFile::bounded(
                    root.join("packs").join(&s.input),
                    s.start_position,
                    s.end_exclusive,
                    s.length,
                )
            })
            .transpose()?;
        let mut phase = placements.clone();
        if s.length == 8192 {
            phase[0].blocks = a.long_blocks;
            phase[0].micro = 1;
        } else if s.length == 4096 {
            phase[0].micro = a.micro_4k;
        }
        team.configure(&phase)?;
        let order = plan::order(s, index);
        let first = a.gpu.first(s.length);
        for group in order[next.next_window..].chunks_exact(n) {
            if team.step() >= stop || cancelled.load(Ordering::Acquire) {
                break;
            }
            let then = Instant::now();
            let windows: Vec<Vec<u32>> = if let Some(file) = &file {
                group
                    .iter()
                    .map(|&i| {
                        let mut v = vec![];
                        file.sequence(i, s.length, &mut v);
                        v
                    })
                    .collect()
            } else {
                let mut data = synthetic(team.step(), s.length);
                group
                    .iter()
                    .map(|&i| std::mem::take(&mut data[i]))
                    .collect()
            };
            let lr = rate(team.step());
            let r = team.update(&mut memory, &windows, first, lr, 1.)?;
            let step = team.step();
            if step <= start + 5 || step.is_multiple_of(50) || step == s.step_after {
                println!(
                    "step={step} slice={index} positions={} predicted={:?} loss={:.6} norm={:.6} lr={lr:e} lookup_lr={:e} tau={:.7} count={} tok/s={:.0}",
                    step * BATCH,
                    r.predicted,
                    r.loss,
                    r.norm,
                    lr * 5.,
                    r.threshold,
                    r.updates,
                    BATCH as f64 / then.elapsed().as_secs_f64()
                );
            }
            if step.is_multiple_of(a.checkpoint_every) {
                generation::save(output, &team, &memory, &run)?;
                saved = step;
            }
        }
        if cancelled.load(Ordering::Acquire) {
            break;
        }
    }
    if team.step() != saved {
        generation::save(output, &team, &memory, &run)?;
    }
    println!("stopped at synchronized step {}", team.step());
    Ok(())
}
