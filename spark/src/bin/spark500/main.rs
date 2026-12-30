//! Disposable training benchmark. No checkpoint is read or written.

use anyhow::{Result, ensure};
use clap::Parser;
use rusting_brain::{NgramMemory, TokenBatch, TransformerLm};
use spark_training::spark500::{CORE_PARAMS, LOOKUP_VALUES, MTP_PARAMS, with_mtp as spark500};
use spark_training::{
    tokens::Corpus,
    training::{self, Device, gather_memory},
};
use std::{io::Write, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    device: Device,
    /// 0 removes the head, 1 predicts t+2, 2 also predicts t+3.
    #[arg(long, default_value_t = 1)]
    mtp_depth: usize,
    #[arg(long, default_value_t = 2048)]
    seq_len: usize,
    #[arg(long, default_value_t = 16384)]
    positions: usize,
    #[arg(long, default_value_t = 1)]
    batch_size: usize,
    #[arg(long, default_value_t = 10)]
    warmup: usize,
    #[arg(long, default_value_t = 100)]
    steps: usize,
    #[arg(long, default_value_t = 2020)]
    seed: u64,
    /// Optional local u16 fixture with at least (warmup+steps)*positions tokens.
    #[arg(long)]
    tokens: Option<String>,
    /// New CSV file. Existing results cannot be overwritten.
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    second: Option<usize>,
    #[arg(long, default_value_t = 10300)]
    second_budget: usize,
    #[arg(long, default_value_t = 0)]
    first: usize,
    #[arg(long,default_value="host",value_parser=["host","pipeline","bf16"])]
    transport: String,
    /// Estimate a whole-window split during warmup, freeze it for timing.
    #[arg(long)]
    adaptive: bool,
    #[arg(long)]
    second_blocks: Option<usize>,
    #[arg(long)]
    second_micro: Option<usize>,
    /// Separate untimed runs for numerical comparisons only.
    #[arg(long)]
    audit: bool,
}

fn validate(args: &Args) -> Result<usize> {
    ensure!(args.device.gpu, "select --gpu for the CUDA benchmark");
    ensure!(args.mtp_depth <= 2, "choose --mtp-depth 0, 1 or 2");
    ensure!((4..=65536).contains(&args.seq_len), "sequence out of range");
    let micro = args.batch_size.checked_mul(args.seq_len).unwrap_or(0);
    ensure!(
        micro > 0 && args.positions > 0 && args.positions % micro == 0,
        "positions must be a positive multiple of batch-size times seq-len"
    );
    ensure!(
        args.warmup > 0 && args.steps > 0,
        "positive warmup and steps required"
    );
    ensure!(
        args.warmup
            .checked_add(args.steps)
            .and_then(|n| n.checked_mul(args.positions))
            .is_some(),
        "benchmark size overflow"
    );
    Ok(args.positions / micro)
}

// Deterministic throughput fixture. Vary locality without copying any private text.
fn fill(buf: &mut Vec<u32>, len: usize, state: &mut u64) {
    buf.clear();
    for _ in 0..len {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = (*state >> 32) as u32;
        let range = match u >> 30 {
            0 => 16_379,
            1 => 2048,
            _ => 256,
        };
        buf.push(u % range);
    }
}

fn main() -> Result<()> {
    let start_process = Instant::now();
    let args = Args::parse();
    if let Ok(mode) = std::env::var("SPARK_FP8") {
        ensure!(
            args.device.gpu_device == 0 && args.second.is_none() && args.device.mixed_precision,
            "FP8 experiment must run only on GPU 0 with mixed precision"
        );
        ensure!(
            matches!(mode.as_str(), "all" | "gate" | "down" | "backward"),
            "invalid FP8 product set"
        );
        #[cfg(feature = "cuda")]
        rusting_brain::gpu_transformer::enable_spark_fp8(&mode)?;
        println!("native FP8 train mode={mode}");
    }
    let parts = validate(&args)?;
    let total = args.warmup + args.steps;
    let corpus = args
        .tokens
        .as_ref()
        .map(|name| Corpus::open(std::slice::from_ref(name), &[], args.seq_len))
        .transpose()?;
    if let Some(data) = &corpus {
        ensure!(
            data.sequences() >= total * args.positions / args.seq_len,
            "fixture too short"
        );
    }
    // Always draw the head before the routers/fusions. A headless build from
    // the same seed otherwise changes those weights and biases the comparison.
    let config = spark500(args.mtp_depth.max(1));
    config.validate()?;
    let mut memory = NgramMemory::new(config.ngram_memory.clone().unwrap(), config.vocab_size)?;
    ensure!(
        memory.total_rows() * memory.config().width == LOOKUP_VALUES,
        "wrong lookup"
    );
    let mut model = TransformerLm::builder()
        .config(config)
        .aux_loss_weight(0.01)
        .router_z_loss_weight(0.001)
        .z_loss(0.0001)
        .mixed_precision(args.device.mixed_precision)
        .optimizer(training::optimizer("adamw", 0.00015, 0.1, 0.95))
        .seed(args.seed)
        .build()?;
    if args.mtp_depth == 0 {
        model.remove_mtp();
    }
    let params = CORE_PARAMS + if args.mtp_depth == 0 { 0 } else { MTP_PARAMS };
    ensure!(
        model.config == spark500(args.mtp_depth) && model.parameter_counts().total == params,
        "model and expected shape disagree"
    );
    let mut file = std::fs::File::create_new(&args.output)?;
    writeln!(
        file,
        "step,warmup,positions,seconds,lm_loss,mtp_loss,grad_norm,aux_loss,data_s,lookup_s,compute0_s,compute1_s,transfer_s,sync_s,optimizer_s,tau,router_count,targets_lm,targets_d1,targets_d2,clipped,first"
    )?;
    println!(
        "SparkV1.2 core={CORE_PARAMS} trainable_network={params} lookup={LOOKUP_VALUES} mtp={:?} seq={} positions={} microbatch={} accumulated={} fixture={} seed={}",
        model.config.mtp,
        args.seq_len,
        args.positions,
        args.batch_size,
        parts,
        if corpus.is_some() {
            "local"
        } else {
            "synthetic"
        },
        args.seed
    );
    use spark_training::parallel::{Placement, Team};
    use std::time::Duration;
    println!(
        "architecture={:#?} counts={}",
        model.config,
        model.parameter_counts()
    );
    let windows_per_step = args.positions / args.seq_len;
    ensure!(
        !args.adaptive || args.second.is_some(),
        "adaptive tuning requires two GPUs"
    );
    let mut first = if args.second.is_some() {
        args.first
    } else {
        windows_per_step
    };
    ensure!(
        first > 0
            && first <= windows_per_step
            && (args.second.is_none() || first < windows_per_step),
        "invalid split"
    );
    let mut placements = vec![Placement {
        device: Some(args.device.gpu_device),
        micro: args.batch_size,
        blocks: args.device.checkpoint_blocks,
        budget: args.device.gpu_memory_budget_mib,
    }];
    if let Some(id) = args.second {
        placements.push(Placement {
            device: Some(id),
            micro: args.second_micro.unwrap_or(args.batch_size),
            blocks: args.second_blocks.unwrap_or(args.device.checkpoint_blocks),
            budget: args.second_budget,
        });
    }
    #[cfg(feature = "cuda")]
    for p in &placements {
        println!("{}", rusting_brain::multi_gpu::describe(p.device.unwrap())?);
    }
    println!(
        "workers={placements:?} first={first} mixed={} adam8={}",
        args.device.mixed_precision, args.device.adam8
    );
    model.set_8bit_optimizer_state(args.device.adam8)?;
    #[cfg(feature = "cuda")]
    for p in model.params_mut() {
        p.defer_fresh_scratch();
    }
    let mut team = Team::with_transport(
        model,
        &placements,
        &args.transport,
        Duration::from_secs(240),
    )?;
    team.set_lookup_floor(0.000075);
    team.audit = args.audit;
    let mut audit = if args.audit {
        Some(std::io::BufWriter::new(std::fs::File::create_new(
            args.output.with_extension("audit"),
        )?))
    } else {
        None
    };
    let mut state = args.seed;
    let mut windows = vec![Vec::with_capacity(args.seq_len); windows_per_step];
    let mut index = 0;
    let mut times = Vec::with_capacity(args.steps);
    let mut measured = Instant::now();
    println!("startup_s={:.5}", start_process.elapsed().as_secs_f64());
    for step in 0..total {
        if step == args.warmup {
            measured = Instant::now();
        }
        let start = Instant::now();
        for window in &mut windows {
            if let Some(data) = &corpus {
                data.sequence(index, args.seq_len, window);
                ensure!(window.iter().all(|&id| id < 16384), "invalid token");
            } else {
                fill(window, args.seq_len, &mut state);
            }
            index += 1;
        }
        let data = start.elapsed().as_secs_f64();
        let lr = 0.00015 * ((step + 1) as f32 / 1000.).min(1.);
        let r = team.update(&mut memory, &windows, first, lr, 1.)?;
        let sec = start.elapsed().as_secs_f64();
        ensure!(
            team.step() == step + 1
                && (if args.mtp_depth == 0 {
                    r.mtp == 0.
                } else {
                    r.mtp > 0.
                }),
            "invalid update"
        );
        writeln!(
            file,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{first}",
            step + 1,
            step < args.warmup,
            args.positions,
            sec,
            r.loss,
            r.mtp,
            r.norm,
            r.aux,
            data,
            r.lookup.as_secs_f64(),
            r.compute[0].as_secs_f64(),
            r.compute[1].as_secs_f64(),
            r.transfer.as_secs_f64(),
            r.sync.as_secs_f64(),
            r.optimizer.as_secs_f64(),
            r.threshold,
            r.updates,
            r.targets[0],
            r.targets.get(1).unwrap_or(&0),
            r.targets.get(2).unwrap_or(&0),
            u8::from(r.norm > 1.)
        )?;
        if let Some(f) = &mut audit {
            for x in &team.samples {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        if args.adaptive && step < args.warmup {
            first = rusting_brain::multi_gpu::balanced_split(windows_per_step, first, r.compute);
        }
        if step >= args.warmup {
            times.push(sec);
        }
    }
    let wall = measured.elapsed().as_secs_f64();
    #[cfg(feature = "cuda")]
    for p in &placements {
        let id = p.device.unwrap();
        println!(
            "gpu={id} pool_peak_MiB={}",
            rusting_brain::multi_gpu::peak_reserved_bytes(id)? >> 20
        );
    }
    let mut heldout = Vec::new();
    let mut seed = 0x9ca3be1234u64;
    fill(&mut heldout, 2048, &mut seed);
    let then = Instant::now();
    let batch = TokenBatch::new(&[heldout])?;
    let (_, gathered) = gather_memory(&memory, &batch);
    let valid = team.evaluate(batch, gathered)?;
    ensure!(valid.is_finite(), "nonfinite validation");
    println!(
        "heldout_lm={valid} validation_s={:.5}",
        then.elapsed().as_secs_f64()
    );
    let n = times.len();
    times.sort_by(f64::total_cmp);
    let median = (times[n / 2] + times[(n - 1) / 2]) / 2.;
    println!(
        "measured_updates={n} wall_s={wall:.4} positions_s={:.1} median_s={median:.4} p95_s={:.4}",
        (n * args.positions) as f64 / wall,
        times[(95 * n).div_ceil(100) - 1]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_updates_only() {
        let mut args = Args::parse_from(["spark500", "--gpu", "--output", "unused"]);
        assert_eq!(validate(&args).unwrap(), 8);
        args.batch_size = 3;
        assert!(validate(&args).is_err());
        args.batch_size = 1;
        args.mtp_depth = 3;
        assert!(validate(&args).is_err());
    }
    #[test]
    fn fixture_preserves_order() {
        let (mut left, mut right) = (2020, 2020);
        let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
        fill(&mut a, 2048, &mut left);
        fill(&mut b, 2048, &mut left);
        fill(&mut c, 4096, &mut right);
        a.extend(b);
        assert_eq!(a, c);
        assert!(a.iter().all(|&x| x < 16379));
    }
}
