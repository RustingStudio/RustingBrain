//! Synthetic, grouped fit500 updates. No access to production data or trainer slots.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use rusting_brain::{NgramMemory, TokenBatch, TransformerLm, gpu_transformer as gpu, multi_gpu};
use spark_training::{
    fit500::{self, BATCH},
    spark500::{Execution, Layout},
    training,
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    device: training::Device,
    /// All alternatives require independent checkpoints.
    #[arg(long, value_enum, default_value = "spark")]
    layout: Layout,
    #[command(flatten)]
    tuning: fit500::Tuning,
    #[arg(long, default_value_t = 2)]
    warmup: usize,
    #[arg(long, default_value_t = 10)]
    steps: usize,
    #[arg(long)]
    output: PathBuf,
    /// Save to a new scratch directory and reload after warmup. Excludes I/O from timing.
    #[arg(long)]
    roundtrip_dir: Option<PathBuf>,
}

// Artificial document cuts inside eight 2048-position windows per update.
// Match the aggregate fragment, target, grouped batch and padded row counts
// of fit500's five-step replay_layout test, without using any corpus tokens.
const LENGTHS: [&[usize]; 5] = [
    &[
        2048, 2048, 1131, 917, 18, 1442, 588, 911, 452, 462, 223, 662, 436, 84, 37, 347, 297, 185,
        155, 347, 49, 297, 98, 192, 313, 147, 450, 3, 916, 89, 46, 432, 17, 184, 159, 27, 126, 49,
    ],
    &[
        9, 321, 1718, 47, 1316, 135, 550, 370, 1348, 330, 150, 271, 492, 962, 173, 803, 210, 14,
        1021, 385, 174, 499, 495, 162, 333, 417, 327, 400, 118, 387, 161, 238, 420, 210, 168, 239,
        404, 363, 244,
    ],
    &[
        2048, 2048, 9, 2039, 1415, 35, 598, 699, 638, 556, 155, 224, 332, 251, 262, 388, 27, 564,
        193, 445, 247, 22, 669, 4, 262, 94, 112, 146, 32, 161, 89, 109, 100, 67, 220, 237, 626,
        261,
    ],
    &[
        2048, 2048, 1487, 561, 1087, 138, 823, 855, 563, 23, 607, 85, 337, 230, 859, 42, 126, 369,
        33, 152, 73, 275, 207, 224, 144, 370, 570, 204, 345, 130, 231, 263, 43, 305, 108, 202, 27,
        71, 119,
    ],
    &[
        465, 1583, 1573, 475, 428, 410, 1098, 112, 209, 435, 689, 715, 518, 666, 241, 571, 52, 429,
        3, 424, 582, 232, 378, 170, 932, 14, 488, 205, 119, 120, 35, 32, 462, 371, 11, 169, 306,
        662,
    ],
];

fn tokens(seed: u64, step: usize, lengths: &[usize]) -> Vec<Vec<u32>> {
    let mut state = seed.wrapping_add(step as u64);
    lengths
        .iter()
        .map(|&len| {
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = (state >> 32) as u32;
                    u % match u >> 30 {
                        0 => 16379,
                        1 => 2048,
                        _ => 256,
                    }
                })
                .collect()
        })
        .collect()
}

fn prepare(device: &training::Device, m: &mut TransformerLm, layout: Layout) -> Result<()> {
    ensure!(m.config == layout.config());
    let counts = m.parameter_counts();
    ensure!(counts.total == layout.core_params());
    ensure!(counts.active == counts.total && (495_000_000..=510_000_000).contains(&counts.total));
    println!(
        "architecture={layout:?} active={} total={} layers={} width={} ff={}",
        counts.active, counts.total, m.config.n_layers, m.config.d_model, m.config.d_ff
    );
    m.set_8bit_optimizer_state(true)?;
    m.set_checkpoint(0..m.config.n_layers);
    m.set_mixed_precision(true);
    m.set_z_loss(0.0001);
    device.prepare(m, "fit500 synthetic grouped, Adam8, MTP off")
}

fn evaluate(model: &mut TransformerLm, mem: &NgramMemory, step: usize) -> Result<f64> {
    model.set_checkpoint(0..model.config.n_layers);
    let loss = gpu::with_spark_fp8_disabled(|| -> Result<f64> {
        let mut sum = 0.;
        for doc in tokens(0x9ca3be1234, 0, &[2048; 4]) {
            let b = TokenBatch::new(&[&doc])?;
            let (_, g) = training::gather_memory(mem, &b);
            sum += model.validation_lm(&b, &g)? as f64;
        }
        Ok(sum / 4.)
    })?;
    ensure!(loss.is_finite());
    println!("heldout_step={step} synthetic_bf16_lm={loss:.8}");
    Ok(loss)
}

fn roundtrip(
    layout: Layout,
    dir: &Path,
    device: &training::Device,
    mut model: TransformerLm,
    mem: NgramMemory,
    step: usize,
) -> Result<(TransformerLm, NgramMemory)> {
    fs::create_dir(dir)?;
    let weights = dir.join("model.rbw");
    let table = dir.join("model.rbw.ngram");
    training::save_checkpoint(
        &mut model,
        &mem,
        weights.to_str().context("checkpoint path")?,
        &table,
        0,
        step,
    )?;
    gpu::finish_fp8();
    drop((model, mem));
    let mut m = TransformerLm::load_bin(weights)?;
    ensure!(m.optimizer_step() == step);
    m.optimizer = training::optimizer("adamw", 0.00015, 0.1, 0.95);
    m.load_optimizer_state(dir.join("model.rbw.opt"))?;
    ensure!(
        m.optimizer_step() == step
            && fs::read_to_string(dir.join("model.rbw.progress"))? == format!("0 {step}")
    );
    let mem = NgramMemory::load(&table)?;
    m.check_ngram_memory(&mem)?;
    prepare(device, &mut m, layout)?;
    Ok((m, mem))
}

fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        a.device.gpu && a.device.mixed_precision && a.device.checkpoint_blocks == 0,
        "requires mixed CUDA, grouped batches choose checkpoint counts"
    );
    ensure!(
        a.steps > 0 && a.warmup > 0 && a.steps.checked_add(a.warmup).is_some_and(|n| n <= 1000)
    );
    if let Ok(mode) = std::env::var("SPARK_FP8") {
        ensure!(a.device.gpu_device == 0);
        gpu::enable_spark_fp8(&mode)?;
        println!("native FP8 train mode={mode}");
    }
    let mut out = fs::File::create_new(a.output)?;
    writeln!(
        out,
        "step,warmup,positions,seconds,lm_loss,grad_norm,targets,fragments,batches,rows,threshold"
    )?;
    let config = a.layout.config();
    let mut memory = NgramMemory::new(config.ngram_memory.clone().unwrap(), config.vocab_size)?;
    let mut model = TransformerLm::builder()
        .config(config)
        .optimizer(training::optimizer("adamw", 0.00015, 0.1, 0.95))
        .z_loss(0.0001)
        .mixed_precision(true)
        .seed(2020)
        .build()?;
    prepare(&a.device, &mut model, a.layout)?;
    model.check_ngram_memory(&memory)?;
    evaluate(&mut model, &memory, 0)?;
    let mut wall = 0.;
    let end = a.warmup + a.steps;
    for step in 0..end {
        let profile = gpu::fp8_profile::begin(step + 1);
        let start = Instant::now();
        let docs = tokens(2020, step, LENGTHS[step % 5]);
        let (loss, norm, targets, fragments, batches, rows) = fit500::update(
            &mut model,
            &mut memory,
            &docs,
            Execution::Grouped,
            a.tuning,
            step,
        )?;
        model.synchronize()?;
        let seconds = start.elapsed().as_secs_f64();
        drop(profile);
        let done = step + 1;
        ensure!(targets + fragments == BATCH && loss.is_finite() && norm.is_finite());
        let tau = if a.layout == Layout::Spark {
            let t = model.depth_thresholds()[0];
            ensure!(t.is_finite());
            format!("{t:.8}")
        } else {
            String::new()
        };
        writeln!(
            out,
            "{done},{},{BATCH},{seconds:.8},{loss:.8},{norm:.8},{targets},{fragments},{batches},{rows},{tau}",
            step < a.warmup
        )?;
        if step >= a.warmup {
            wall += seconds;
        }
        if done == a.warmup || done == end || done == a.warmup + a.steps / 2 {
            let before = evaluate(&mut model, &memory, done)?;
            if done == a.warmup
                && let Some(dir) = &a.roundtrip_dir
            {
                (model, memory) = roundtrip(a.layout, dir, &a.device, model, memory, done)?;
                let after = evaluate(&mut model, &memory, done)?;
                println!(
                    "resume_step={done} loss_delta={:.8}",
                    (before - after).abs()
                );
                ensure!((before - after).abs() < 0.001, "resume loss mismatch");
            }
        }
    }
    gpu::finish_fp8();
    println!(
        "gpu={} pool_peak_MiB={}",
        a.device.gpu_device,
        multi_gpu::peak_reserved_bytes(a.device.gpu_device)? >> 20
    );
    println!(
        "measured_updates={} wall_s={wall:.6} positions_s={:.1}",
        a.steps,
        (a.steps * BATCH) as f64 / wall
    );
    Ok(())
}

#[test]
fn matches_replay_layout_totals() -> Result<()> {
    let mut counts = (0, 0, 0, 0);
    for (step, lengths) in LENGTHS.iter().enumerate() {
        let docs = tokens(2020, step, lengths);
        let mut used = 0;
        for doc in &docs {
            ensure!(doc.len() > 1 && used % 2048 + doc.len() <= 2048);
            used += doc.len();
        }
        assert_eq!(used, BATCH);
        counts.0 += docs.len();
        for group in spark_training::spark500::groups(&docs, Execution::Grouped) {
            let batch = TokenBatch::new(&group)?;
            counts.1 += 1;
            counts.2 += batch.predicted();
            counts.3 += batch.rows();
        }
    }
    assert_eq!(counts, (192, 74, 81728, 84546));
    Ok(())
}
