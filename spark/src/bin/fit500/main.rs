//! Single-GPU SparkV1.2-500M. Resume only from a complete, verified update.
mod stream;
use anyhow::{Context, Result, ensure};
use clap::Parser;
use rusting_brain::gpu_transformer as gpu;
use rusting_brain::{NgramMemory, TokenBatch, TransformerLm, causal_lm_loss_batch};
#[cfg(test)]
use spark_training::fit500::BRIDGE;
use spark_training::fit500::{BATCH, TOTAL, rate, update};
#[cfg(test)]
use spark_training::spark500::groups;
use spark_training::spark500::{self, Execution};
use spark_training::{
    tokens::TokenFile,
    training::{self, gather_memory},
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
use stream::{Corpus, LENGTHS, POSITIONS, cursor, group};

const DOMAIN: [&str; 6] = [
    "web_2048",
    "de_wiki_2048",
    "rust_2048",
    "wiki_4096",
    "de_web_2048",
    "books_4096",
];
#[derive(Parser)]
struct Args {
    #[command(flatten)]
    device: training::Device,
    /// Alternative architectures start in a fresh run directory. Resume with the same layout.
    #[arg(long, value_enum, default_value = "spark")]
    layout: spark500::Layout,
    #[arg(long)]
    inputs: PathBuf,
    #[arg(long)]
    run: PathBuf,
    #[arg(long)]
    resume: bool,
    #[arg(long,default_value_t=TOTAL)]
    until: usize,
    /// GPU batching and activation checkpointing policy.
    #[arg(long, value_enum, default_value_t=Execution::Serial)]
    execution: Execution,
    /// Experimental E4M3 training on CUDA device 0 (SM 12.0). Validation stays mixed BF16.
    /// Use all for FFN, wide to include large 1280-input projections, or wgrad
    /// to add only their backward products to FFN. Compact uses wide
    /// with BF16 gate/up activations and down input gradients.
    #[arg(long, value_parser = ["all", "gate", "down", "backward", "wide", "wgrad", "compact"])]
    fp8: Option<String>,
    #[command(flatten)]
    tuning: spark_training::fit500::Tuning,
    /// Replay the next N updates from CURRENT in memory. Never save or append logs.
    #[arg(long, requires="resume", value_parser=clap::value_parser!(std::num::NonZeroUsize))]
    probe_steps: Option<std::num::NonZeroUsize>,
}

fn check(dir: &Path, record: &str) -> Result<()> {
    ensure!(
        Command::new("sha256sum")
            .args(["--quiet", "-c", record])
            .current_dir(dir)
            .status()?
            .success(),
        "checksum mismatch in {}",
        dir.display()
    );
    Ok(())
}

fn slot(s: &str) -> Result<&str> {
    ensure!(matches!(s, "a" | "b"), "invalid checkpoint slot");
    Ok(s)
}
fn cursor_record(step: usize, layout: spark500::Layout) -> String {
    let old = metadata(step);
    if layout == spark500::Layout::Spark {
        old
    } else {
        format!("layout={layout:?} {old}")
    }
}

fn threshold(layout: spark500::Layout, model: &TransformerLm, precision: usize) -> Result<String> {
    if layout == spark500::Layout::Spark {
        let t = model.depth_thresholds()[0];
        ensure!(t.is_finite());
        Ok(format!("{t:.precision$}"))
    } else {
        ensure!(model.depth_thresholds().is_empty());
        Ok(String::new())
    }
}

fn metadata(step: usize) -> String {
    format!(
        "spark500-v1 seed=2020 Adam8 MTP=off step={step} positions={} windows={:?} next_lr={:.10}\n",
        (step * BATCH).min(POSITIONS),
        cursor(step),
        rate(step)
    )
}
fn save(args: &Args, model: &mut TransformerLm, mem: &NgramMemory) -> Result<()> {
    let step = model.optimizer_step();
    let current = args.run.join("CURRENT");
    let old = if current.exists() {
        fs::read_to_string(&current)?
    } else {
        "b".into()
    };
    let next = if slot(&old)? == "a" { "b" } else { "a" };
    ensure!(old != next);
    let dir = args.run.join(next);
    let df = Command::new("df")
        .args(["-B1", "--output=avail"])
        .arg(&args.run)
        .output()?;
    let bytes = std::str::from_utf8(&df.stdout)?
        .split_whitespace()
        .last()
        .context("df")?
        .parse::<u64>()?;
    ensure!(
        df.status.success() && bytes > 10_000_000_000,
        "insufficient disk space, previous checkpoint retained"
    );
    let start = Instant::now();
    training::save_checkpoint(
        model,
        mem,
        dir.join("model.rbw").to_str().unwrap(),
        &dir.join("model.rbw.ngram"),
        0,
        step,
    )?;
    fs::copy(args.inputs.join("SHA256SUMS"), dir.join("inputs.sha256"))?;
    fs::write(dir.join("cursor.txt"), cursor_record(step, args.layout))?;
    let digest = Command::new("sha256sum")
        .current_dir(&dir)
        .args([
            "model.rbw",
            "model.rbw.opt",
            "model.rbw.ngram",
            "model.rbw.progress",
            "inputs.sha256",
            "cursor.txt",
        ])
        .output()?;
    ensure!(digest.status.success());
    fs::write(dir.join("state.sha256"), digest.stdout)?;
    for f in [
        "model.rbw",
        "model.rbw.opt",
        "model.rbw.ngram",
        "model.rbw.progress",
        "inputs.sha256",
        "cursor.txt",
        "state.sha256",
    ] {
        fs::File::open(dir.join(f))?.sync_all()?;
    }
    fs::File::open(&dir)?.sync_all()?;
    let tmp = args.run.join("NEXT");
    fs::write(&tmp, next)?;
    fs::File::open(&tmp)?.sync_all()?;
    fs::rename(tmp, current)?;
    fs::File::open(&args.run)?.sync_all()?;
    println!(
        "saved step={step} slot={next} seconds={:.2}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn validate(
    args: &Args,
    model: &mut TransformerLm,
    mem: &NgramMemory,
    step: usize,
    k: usize,
) -> Result<()> {
    gpu::with_spark_fp8_disabled(|| validate_mixed(args, model, mem, step, k))
}

fn validate_mixed(
    args: &Args,
    model: &mut TransformerLm,
    mem: &NgramMemory,
    step: usize,
    k: usize,
) -> Result<()> {
    model.set_checkpoint(0..model.config.n_layers);
    let mut scores = vec![];
    let mut report = String::from("step,domain,windows,loss,repeat\n");
    for d in DOMAIN {
        let file = TokenFile::open(
            args.inputs
                .join(format!("validation/val_{d}.u16"))
                .to_str()
                .unwrap(),
        )?;
        let width = if d.ends_with("4096") { 4096 } else { 2048 };
        ensure!(file.sequences(width) >= k);
        let mut v = vec![];
        let mut loss = 0f64;
        let mut repeats = 0;
        for i in 0..k {
            file.sequence(i, width, &mut v);
            v.truncate(2048);
            let batch = TokenBatch::new(&[&v])?;
            let (_, g) = gather_memory(mem, &batch);
            let (pred, cache) = model.forward_batch_memory(&batch, &g)?;
            loss += causal_lm_loss_batch(&pred, &batch)?.loss as f64;
            if args.layout == spark500::Layout::Spark {
                repeats += cache.depth_active()[1].iter().filter(|&&a| a).count();
            }
        }
        let value = loss / k as f64;
        let repeat = repeats as f64 / (k * 2048) as f64;
        ensure!(value.is_finite());
        scores.push(value);
        println!("val step={step} domain={d} n={k} loss={value:.5} repeat={repeat:.4}");
        report.push_str(&format!("{step},{d},{k},{value:.7},{repeat:.6}\n"));
    }
    let mean = scores[..4].iter().sum::<f64>() / 4.;
    println!("validation step={step} original_four={mean:.6}");
    if args.probe_steps.is_none() {
        fs::write(args.run.join(format!("validation-{step}.csv")), report)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.device.gpu && args.device.mixed_precision);
    // The benchmark environment variable must never opt a real run into FP8.
    if let Some(mode) = &args.fp8 {
        ensure!(
            args.device.gpu_device == 0,
            "experimental FP8 requires GPU 0"
        );
        gpu::enable_spark_fp8(mode)?;
        println!("native FP8 train mode={mode}, mixed BF16 validation");
    }
    let result = run(args);
    gpu::finish_fp8();
    result
}

fn run(args: Args) -> Result<()> {
    ensure!((1..=TOTAL).contains(&args.until));
    check(&args.inputs, "SHA256SUMS")?;
    let train = Corpus::open(&args.inputs)?;
    let config = args.layout.config();
    let optimizer = training::optimizer("adamw", 0.00015, 0.1, 0.95);
    let (mut model, mut memory) = if args.resume {
        let label = fs::read_to_string(args.run.join("CURRENT"))?;
        let dir = args.run.join(slot(&label)?);
        check(&dir, "state.sha256")?;
        ensure!(fs::read(dir.join("inputs.sha256"))? == fs::read(args.inputs.join("SHA256SUMS"))?);
        let mut m = TransformerLm::load_bin(dir.join("model.rbw"))?;
        let step = m.optimizer_step();
        ensure!(
            m.config == config
                && fs::read_to_string(dir.join("cursor.txt"))? == cursor_record(step, args.layout),
            "checkpoint layout or cursor does not match the requested run"
        );
        m.optimizer = optimizer;
        m.load_optimizer_state(dir.join("model.rbw.opt"))?;
        ensure!(
            step == m.optimizer_step()
                && fs::read_to_string(dir.join("model.rbw.progress"))? == format!("0 {step}")
        );
        (m, NgramMemory::load(&dir.join("model.rbw.ngram"))?)
    } else {
        fs::create_dir(&args.run)?;
        let m = TransformerLm::builder()
            .config(config.clone())
            .optimizer(optimizer)
            .z_loss(0.0001)
            .mixed_precision(true)
            .seed(2020)
            .build()?;
        (
            m,
            NgramMemory::new(config.ngram_memory.clone().unwrap(), config.vocab_size)?,
        )
    };
    ensure!(
        model.config == config
            && model.config.mtp.is_none()
            && model.parameter_counts().total == args.layout.core_params()
    );
    model.check_ngram_memory(&memory)?;
    ensure!(memory.total_rows() * memory.config().width == spark500::LOOKUP_VALUES);
    model.set_8bit_optimizer_state(true)?;
    model.set_checkpoint(0..model.config.n_layers);
    model.set_z_loss(0.0001);
    model.set_mixed_precision(true);
    args.device.prepare(
        &mut model,
        &format!("Spark 500M {:?}, Adam8, MTP off", args.layout),
    )?;
    let start = model.optimizer_step();
    println!(
        "start={start} target={} positions={} core={} lookup={}",
        args.until,
        (args.until * BATCH).min(POSITIONS),
        model.parameter_counts().total,
        memory.total_rows() * memory.config().width
    );
    println!("{}", cursor_record(start, args.layout));
    ensure!(start < args.until);
    println!("execution={:?} tuning={:?}", args.execution, args.tuning);
    if let Some(steps) = args.probe_steps {
        ensure!(steps.get() <= args.until - start);
        let end = start + steps.get();
        println!("mode,step,length,targets,fragments,batches,rows,seconds,loss,norm,threshold");
        for step in start..end {
            let time = Instant::now();
            let (loss, norm, targets, docs, batches, rows) = update(
                &mut model,
                &mut memory,
                &train.read(step)?,
                args.execution,
                args.tuning,
                step,
            )?;
            model.synchronize()?;
            let seconds = time.elapsed().as_secs_f64();
            let tau = threshold(args.layout, &model, 7)?;
            println!(
                "probe,{},{},{targets},{docs},{batches},{rows},{seconds:.5},{loss:.7},{norm:.6},{tau}",
                step + 1,
                LENGTHS[group(step).0]
            );
        }
        return validate(&args, &mut model, &memory, end, 4);
    }
    let mut log = fs::File::create_new(
        args.run
            .join(format!("updates-from-{start}-{}.csv", std::process::id())),
    )?;
    writeln!(
        log,
        "step,positions,length,lr,loss,norm,threshold,positions_s,targets,fragments"
    )?;
    let mut saved = start;
    for step in start..args.until {
        if args.run.join("PAUSE").exists() {
            if step != saved || !args.resume && step == start {
                save(&args, &mut model, &memory)?;
            }
            println!("paused step={step}");
            return Ok(());
        }
        let now = Instant::now();
        let (k, _, count) = group(step);
        let n = LENGTHS[k];
        let (loss, norm, targets, docs, _, _) = update(
            &mut model,
            &mut memory,
            &train.read(step)?,
            args.execution,
            args.tuning,
            step,
        )?;
        let done = step + 1;
        let tau = threshold(args.layout, &model, 6)?;
        let speed = (n * count) as f64 / now.elapsed().as_secs_f64();
        writeln!(
            log,
            "{done},{},{n},{:.10},{loss:.6},{norm:.5},{tau},{speed:.1},{targets},{docs}",
            (done * BATCH).min(POSITIONS),
            rate(step)
        )?;
        if done <= start + 5 || done % 10 == 0 {
            println!(
                "step={done} length={n} loss={loss:.5} norm={norm:.4} targets={targets} fragments={docs} positions/s={speed:.0}"
            );
        }
        if done == 100 || done % 500 == 0 || done == args.until {
            save(&args, &mut model, &memory)?;
            saved = done;
            if done <= 100 || done % 1000 == 0 || done == args.until {
                validate(
                    &args,
                    &mut model,
                    &memory,
                    done,
                    if done <= 2 {
                        2
                    } else if done <= 100 {
                        8
                    } else {
                        32
                    },
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn schedule_bounds() {
    assert!((rate(0) - 1.5e-7).abs() < 1e-12);
    assert!((rate(BRIDGE - 1) - 0.00015).abs() < 1e-10);
    assert!((rate(TOTAL - 1) - 0.000015).abs() < 1e-10);
    for step in 0..TOTAL {
        assert!(rate(step) > 0. && rate(step) <= 0.000150001);
    }
}

#[test]
fn probes_require_a_checkpoint_and_positive_step_count() {
    let parse = |extra: &[&str]| {
        Args::try_parse_from(
            ["fit500", "--gpu", "--inputs", "data", "--run", "run"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
    };
    assert!(parse(&["--probe-steps", "5"]).is_err());
    assert!(parse(&["--resume", "--probe-steps", "0"]).is_err());
    assert_eq!(parse(&[]).unwrap().execution, Execution::Serial);
    let plain = parse(&[]).unwrap();
    assert!(plain.fp8.is_none() && !plain.tuning.reuse_weights);
    assert_eq!(plain.tuning.group_rows, None);
    assert_eq!(plain.tuning.group_overhead, None);
    assert_eq!(
        parse(&["--group-overhead", "320"])
            .unwrap()
            .tuning
            .group_overhead,
        Some(320)
    );
    assert!(parse(&["--group-overhead", "8193"]).is_err());
    assert_eq!(plain.tuning.group_checkpoints, None);
    assert_eq!(plain.layout, spark500::Layout::Spark);
    assert_eq!(cursor_record(5, plain.layout), metadata(5));
    let wide = parse(&["--layout", "gqa12"]).unwrap();
    assert_eq!(wide.layout, spark500::Layout::Gqa12);
    assert_ne!(
        cursor_record(5, plain.layout),
        cursor_record(5, wide.layout)
    );
    assert!(parse(&["--fp8", "int8"]).is_err());
    for mode in ["wide", "wgrad", "compact"] {
        assert_eq!(parse(&["--fp8", mode]).unwrap().fp8.as_deref(), Some(mode));
    }
    assert!(parse(&["--group-checkpoints", "25"]).is_err());
    assert!(parse(&["--group-rows", "0"]).is_err());
    assert_eq!(
        parse(&["--fp8", "all"]).unwrap().fp8.as_deref(),
        Some("all")
    );
    let args = parse(&["--resume", "--probe-steps", "5", "--execution", "grouped"]).unwrap();
    assert_eq!(args.execution, Execution::Grouped);
    assert_eq!(args.probe_steps.unwrap().get(), 5);
}

#[test]
#[ignore = "requires SPARK500_DATA pointing to the original 4B pack"]
fn replay_layout() -> Result<()> {
    let root = PathBuf::from(std::env::var("SPARK500_DATA")?);
    check(&root, "SHA256SUMS")?;
    let train = Corpus::open(&root)?;
    let mut totals = (0, 0, 0, 0);
    for step in 8887..8892 {
        let docs = train.read(step)?;
        totals.0 += groups(&docs, Execution::Serial).len();
        for seq in groups(&docs, Execution::Grouped) {
            let b = TokenBatch::new(&seq)?;
            totals.1 += 1;
            totals.2 += b.predicted();
            totals.3 += b.rows();
        }
    }
    assert_eq!(totals, (192, 74, 81728, 84546));
    Ok(())
}
