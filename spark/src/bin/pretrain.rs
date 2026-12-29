//! SparkV1.2 single-device pretraining and evaluation.
//! The existing 200M configuration remains the default.
use spark_training::spark500 as candidate;

use anyhow::{Context, Result, bail};
use clap::Parser;
use spark_training::architecture::{CORE_PARAMS, LOOKUP_VALUES, spark12};
use spark_training::tokens::Corpus;
use spark_training::training::{self, gather_memory, save_checkpoint};

use rand::SeedableRng;
use rand::seq::SliceRandom;
use rusting_brain::{NgramMemory, Optimizer, TokenBatch, TransformerLm};

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(args_override_self = true)]
struct Args {
    /// Select the 500M candidate instead of the default 200M model.
    #[arg(long)]
    spark500: bool,

    /// 500M only. Zero drops the training head. The default predicts t+2.
    #[arg(long, requires = "spark500", value_parser = clap::value_parser!(u8).range(0..=2))]
    mtp_depth: Option<u8>,

    /// Pre-tokenized training corpus (`u16` ids in the selected vocabulary). Several files
    /// train as one shuffled stream; a file listed twice counts twice.
    #[arg(long, num_args = 1.., required_unless_present = "eval_only")]
    tokens: Vec<String>,

    /// Separate validation corpora. When omitted, the tail of the training
    /// stream is held out according to `--val-fraction`.
    #[arg(long, num_args = 1..)]
    val_tokens: Vec<String>,

    /// Fraction of training windows held out when no `--val-tokens` is given.
    #[arg(long, default_value_t = 0.0)]
    val_fraction: f32,

    /// Tokens per training sequence (the model's context during training).
    #[arg(long, default_value_t = 2048)]
    seq_len: usize,

    /// Sequences per micro-batch.
    #[arg(long, default_value_t = 1)]
    batch_size: usize,

    /// Micro-batches accumulated per optimizer step.
    #[arg(long, default_value_t = 1)]
    accumulate: usize,

    #[arg(long, default_value_t = 1)]
    epochs: usize,

    /// Peak learning rate of the model (and the reference for `--ngram-lr`).
    #[arg(long, default_value_t = 2e-4)]
    learning_rate: f32,

    /// Row-wise Adagrad learning rate for the separate n-gram tables.
    /// Defaults to five times `--learning-rate`.
    #[arg(long)]
    ngram_lr: Option<f32>,

    #[arg(long, default_value_t = 1000)]
    warmup_steps: usize,

    /// Cosine decays to this fraction of peak, then holds.
    #[arg(long, default_value_t = 0.1)]
    min_lr_ratio: f32,

    /// Optimizer steps the cosine decays over. 0 = all planned steps.
    #[arg(long, default_value_t = 0)]
    total_steps: usize,

    /// Step where this LR schedule began. Keeps Adam moments and global steps on continuation.
    #[arg(long, default_value_t = 0, requires = "resume")]
    schedule_start_step: usize,

    #[arg(long, default_value = "adamw", value_parser = ["adamw", "muon"])]
    optimizer: String,

    /// AdamW beta2. Spark uses 0.95.
    #[arg(long, default_value_t = 0.95)]
    beta2: f32,

    /// Decoupled weight decay.
    #[arg(long, default_value_t = 0.1)]
    weight_decay: f32,

    /// Global gradient-norm clip (0 = off).
    #[arg(long, default_value_t = 1.0)]
    clip_norm: f32,

    /// LM-head z-loss weight (0 = off).
    #[arg(long, default_value_t = 1e-4)]
    z_loss: f32,

    /// Separate n-gram memory file (default `<checkpoint>.ngram`).
    #[arg(long)]
    ngram_file: Option<String>,

    #[command(flatten)]
    device: training::Device,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long, default_value = "runs/spark12/model.rbw")]
    checkpoint: String,

    #[command(flatten)]
    intervals: training::Intervals,

    /// Evaluate an existing checkpoint on --val-tokens without optimizer state or writes.
    #[arg(long, requires = "val_tokens", conflicts_with_all = ["resume", "reset_progress"])]
    eval_only: bool,

    /// Validation windows scored per validation corpus.
    #[arg(long, default_value_t = 100)]
    eval_sequences: usize,

    /// Resume from `--checkpoint`, its `.opt`, `.progress` and `.ngram` files.
    #[arg(long)]
    resume: bool,

    /// With `--resume`: keep weights/optimizer/step, restart the data order.
    #[arg(long)]
    reset_progress: bool,

    /// Append one CSV row per optimizer step.
    #[arg(long)]
    log: Option<String>,

    /// Skip the check for token IDs outside the selected vocabulary.
    #[arg(long)]
    skip_vocab_check: bool,
}

/// Path part of a `path@offset` spec, matching `TokenFile::open`.
fn spec_path(spec: &str) -> &str {
    match spec.rsplit_once('@') {
        Some((path, offset)) if offset.parse::<usize>().is_ok() => path,
        _ => spec,
    }
}

/// Reject token files containing ids outside the model's vocabulary. An
/// accidentally reused 49k-token corpus would otherwise fail deep in a kernel
/// with an out-of-range target.
fn check_vocab_files(specs: &[String], vocab: usize) -> Result<()> {
    for spec in specs {
        let path = spec_path(spec);
        for (index, token) in spark_training::tokens::TokenFile::open(path)?
            .ids()
            .enumerate()
        {
            let id = usize::from(token);
            if id >= vocab {
                bail!(
                    "{path}: token {id} at index {index} is outside the model vocabulary of {vocab}; \
                     repack the data with the selected model’s tokenizer"
                );
            }
        }
    }
    Ok(())
}

/// Limit each evaluation forward to a single long sequence or
/// up to 4096 tokens in shorter sequences.
fn eval_batch(args: &Args) -> usize {
    args.batch_size.min((4096 / args.seq_len).max(1))
}

fn build_model(args: &Args, optimizer: &Optimizer) -> Result<TransformerLm> {
    // Keep RNG draws for depth routing and memory fusions identical with MTP off.
    let depth = usize::from(args.mtp_depth.unwrap_or(1));
    let init = if args.spark500 {
        candidate::with_mtp(depth.max(1))
    } else {
        spark12()
    };
    let mut model = TransformerLm::builder()
        .config(init)
        .aux_loss_weight(0.01)
        .router_z_loss_weight(0.001)
        .z_loss(args.z_loss)
        .mixed_precision(args.device.mixed_precision && args.device.gpu)
        .optimizer(optimizer.clone())
        .seed(args.seed)
        .build()?;
    if args.spark500 && depth == 0 {
        model.remove_mtp();
    }
    Ok(model)
}

/// Mean next-token loss over `count` windows of `corpus`, read-only for the
/// n-gram tables (never accumulates or steps them).
fn mean_loss(
    model: &TransformerLm,
    memory: &NgramMemory,
    corpus: &Corpus,
    offset: usize,
    count: usize,
    args: &Args,
) -> Result<f32> {
    let mut total = 0.0f64;
    let batch = eval_batch(args);
    let mut scratch: Vec<Vec<u32>> = vec![Vec::with_capacity(args.seq_len); batch];
    let mut done = 0usize;
    while done < count {
        let n = batch.min(count - done);
        for (slot, buf) in scratch[..n].iter_mut().enumerate() {
            corpus.sequence(offset + done + slot, args.seq_len, buf);
        }
        let token_batch = TokenBatch::new(&scratch[..n])?;
        let (_, gathered) = gather_memory(memory, &token_batch);
        // RustingBrain 6.1's `evaluate` / `evaluate_memory` calls the MTP head
        // on `cache.final_input`, which the CUDA forward leaves empty (it keeps
        // activations on the device). Read the trunk logits directly instead
        // and apply the next-token loss ourselves; this also keeps the memory
        // tables read-only during evaluation.
        let loss = model.validation_lm(&token_batch, &gathered)?;
        total += loss as f64 * n as f64;
        done += n;
    }
    Ok((total / count as f64) as f32)
}

fn main() -> Result<()> {
    let run_started = Instant::now();
    let mut args = Args::parse();
    // The full-size feature is experimental. Use the same setting on resume.
    if let Ok(mode) = std::env::var("SPARK_FP8") {
        if !cfg!(feature = "cuda")
            || !args.spark500
            || !args.device.gpu
            || args.device.gpu_device != 0
            || !args.device.mixed_precision
            || !matches!(mode.as_str(), "all" | "gate" | "down" | "backward")
            || !(1024..=8192).contains(&(args.seq_len.saturating_mul(args.batch_size)))
        {
            bail!(
                "SPARK_FP8 requires Spark500, mixed CUDA GPU 0 and 1024..8192 microbatch positions"
            );
        }
        #[cfg(feature = "cuda")]
        rusting_brain::gpu_transformer::enable_spark_fp8(&mode)?;
        println!("native FP8 train mode={mode}");
    }
    #[cfg(feature = "cuda")]
    struct FlushFp8;
    #[cfg(feature = "cuda")]
    impl Drop for FlushFp8 {
        fn drop(&mut self) {
            rusting_brain::gpu_transformer::finish_fp8();
        }
    }
    #[cfg(feature = "cuda")]
    let _flush = FlushFp8;
    let (config, network, lookup) = if args.spark500 {
        if args.checkpoint == "runs/spark12/model.rbw" {
            bail!("choose a distinct --checkpoint for --spark500");
        }
        let depth = usize::from(args.mtp_depth.unwrap_or(1));
        if args.seq_len < depth + 2 {
            bail!("sequence too short for the selected MTP depth");
        }
        let extra = if depth > 0 { candidate::MTP_PARAMS } else { 0 };
        (
            candidate::with_mtp(depth),
            candidate::CORE_PARAMS + extra,
            candidate::LOOKUP_VALUES,
        )
    } else {
        (spark12(), CORE_PARAMS, LOOKUP_VALUES)
    };
    let vocab = config.vocab_size;
    println!(
        "SparkV1.2 network={network} lookup={lookup} vocabulary={vocab} mtp={:?}",
        config.mtp
    );
    if args.eval_only {
        if args.eval_sequences == 0 {
            bail!("--eval-only requires at least one evaluation window");
        }
        // Reuse a validation input to initialize the read-only loop.
        args.tokens = vec![args.val_tokens[0].clone()];
    }
    if !args.eval_only && !args.resume && Path::new(&args.checkpoint).exists() {
        bail!("checkpoint exists, choose another --checkpoint or use --resume");
    }
    args.intervals.validate()?;
    if args.seq_len < 2 {
        bail!("--seq-len must be at least 2");
    }
    if args.seq_len > config.max_seq_len {
        bail!(
            "--seq-len {} exceeds --max-seq-len {}",
            args.seq_len,
            config.max_seq_len
        );
    }
    if args.reset_progress && !args.resume {
        bail!("--reset-progress only makes sense with --resume");
    }
    if args.batch_size == 0 || args.accumulate == 0 || args.epochs == 0 {
        bail!("--batch-size, --accumulate and --epochs must be positive");
    }

    if !args.skip_vocab_check {
        let mut all = args.tokens.clone();
        all.extend(args.val_tokens.iter().cloned());
        check_vocab_files(&all, vocab)?;
    }

    let tokens = Corpus::open(&args.tokens, &[], args.seq_len)
        .with_context(|| format!("opening training tokens {:?}", args.tokens))?;
    let sequence_count = tokens.sequences();
    if sequence_count == 0 {
        bail!(
            "{} hold {} tokens, fewer than one sequence of {}",
            args.tokens.join(", "),
            tokens.tokens(),
            args.seq_len
        );
    }
    println!(
        "{} training file(s): {} tokens, {sequence_count} windows of {}",
        args.tokens.len(),
        tokens.tokens(),
        args.seq_len
    );

    // Separate validation corpora are used whole; without them the tail of
    // the training stream is held out. The first target picks nothing here
    // (no .best is written); all are logged.
    let mut val_sets: Vec<(String, Corpus)> = Vec::new();
    for file in &args.val_tokens {
        let corpus = Corpus::open(std::slice::from_ref(file), &[], args.seq_len)?;
        if corpus.sequences() == 0 {
            bail!(
                "--val-tokens {file} holds fewer than one window of {}",
                args.seq_len
            );
        }
        let name = Path::new(file)
            .file_stem()
            .map_or(file.clone(), |s| s.to_string_lossy().into_owned());
        println!(
            "validation {name}: {} tokens, {} windows",
            corpus.tokens(),
            corpus.sequences()
        );
        val_sets.push((name, corpus));
    }
    let val_count = if !val_sets.is_empty() {
        0
    } else if args.val_fraction > 0.0 && sequence_count > 1 {
        ((sequence_count as f32 * args.val_fraction) as usize).clamp(1, sequence_count - 1)
    } else {
        0
    };
    let train_count = sequence_count - val_count;
    if val_count > 0 {
        println!("holding out {val_count} windows for validation");
    }
    let mut targets: Vec<(String, &Corpus, usize, usize)> = val_sets
        .iter()
        .map(|(name, c)| (name.clone(), c, 0, c.sequences().min(args.eval_sequences)))
        .collect();
    if val_count > 0 {
        targets.push((
            "val".into(),
            &tokens,
            train_count,
            val_count.min(args.eval_sequences),
        ));
    }

    let ngram_path = args
        .ngram_file
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("{}.ngram", args.checkpoint)));
    let optimizer_state_path = format!("{}.opt", args.checkpoint);

    let optimizer = training::optimizer(
        &args.optimizer,
        args.learning_rate,
        args.weight_decay,
        args.beta2,
    );
    let mut memory = if args.resume || args.eval_only {
        if !Path::new(&args.checkpoint).is_file() {
            bail!(
                "--resume needs an existing checkpoint, and {} is not a file",
                args.checkpoint
            );
        }
        if !ngram_path.is_file() {
            bail!(
                "--resume needs the n-gram memory at {}, pass --ngram-file if it is elsewhere",
                ngram_path.display()
            );
        }
        NgramMemory::load(&ngram_path)
            .with_context(|| format!("loading n-gram memory {}", ngram_path.display()))?
    } else {
        NgramMemory::new(config.ngram_memory.clone().unwrap(), vocab)?
    };
    println!(
        "n-gram memory: {} tables, {} rows total, {} values ({} MB tables + accumulators)",
        memory.config().tables(),
        memory.total_rows(),
        memory.total_rows() * memory.config().width,
        (memory.total_rows() * (memory.config().width + 1) * 4) / (1024 * 1024)
    );

    let mut model = if args.resume || args.eval_only {
        println!("loading checkpoint {}", args.checkpoint);
        let mut model = TransformerLm::load_bin(&args.checkpoint)?;
        model.check_ngram_memory(&memory)?;
        model.set_mixed_precision(args.device.mixed_precision && args.device.gpu);
        model.optimizer = optimizer.clone();
        if args.seq_len > model.config.max_seq_len {
            bail!(
                "--seq-len {} exceeds the checkpoint's max_seq_len of {}",
                args.seq_len,
                model.config.max_seq_len
            );
        }
        if args.resume {
            if !Path::new(&optimizer_state_path).is_file()
                || !Path::new(&format!("{}.progress", args.checkpoint)).is_file()
            {
                bail!("SparkV1.2 resume requires matching .opt and .progress files");
            }
            model.load_optimizer_state(&optimizer_state_path)?;
            println!("restored optimizer at step {}", model.optimizer_step());
        }
        model
    } else {
        build_model(&args, &optimizer)?
    };
    if model.config != config
        || model.parameter_counts().total != network
        || memory.total_rows() * memory.config().width != lookup
    {
        bail!("checkpoint does not match the SparkV1.2 architecture");
    }
    println!("parameter counts: {}", model.parameter_counts());
    model.set_z_loss(args.z_loss);
    training::create_parent(Path::new(&args.checkpoint))?;
    args.device.prepare(
        &mut model,
        if args.eval_only {
            "evaluating"
        } else {
            "training"
        },
    )?;

    if args.eval_only {
        for (name, corpus, offset, count) in &targets {
            let loss = mean_loss(&model, &memory, corpus, *offset, *count, &args)?;
            println!(
                "{name}: windows={count} val_loss={loss:.5} ppl={:.2}",
                loss.exp()
            );
        }
        return Ok(());
    }

    let mut header = "step,tokens,lr,ngram_lr,lm_loss,aux_loss,mtp_loss,grad_norm,clipped,tok_per_sec,tau_2,tau_3".to_owned();
    for (name, ..) in &targets {
        header.push(',');
        header.push_str(name);
    }
    let mut csv = training::log_file(args.log.as_deref(), &header)?;
    let (start_epoch, start_batches) = training::progress(
        &args.checkpoint,
        args.resume,
        args.reset_progress,
        model.optimizer_step(),
    );
    if start_epoch >= args.epochs {
        println!(
            "checkpoint already finished {start_epoch} epochs; raise --epochs above that to train further"
        );
        return Ok(());
    }
    let mut step = model.optimizer_step();
    if step < args.schedule_start_step {
        bail!(
            "checkpoint step {step} precedes LR schedule start {}",
            args.schedule_start_step
        );
    }
    if args.intervals.reached_limit(step) {
        println!("checkpoint is at step {step}, already at or above --max-steps");
        return Ok(());
    }

    let steps_per_epoch = train_count.div_ceil(args.batch_size * args.accumulate);
    let planned_steps = steps_per_epoch * args.epochs;
    let ngram_peak_lr = args.ngram_lr.unwrap_or(args.learning_rate * 5.0);
    let cosine_total = if args.total_steps > 0 {
        args.total_steps
    } else {
        planned_steps
    };
    let end_step = args.schedule_start_step + cosine_total;
    let schedule = training::schedule(
        args.learning_rate,
        args.warmup_steps,
        cosine_total,
        args.min_lr_ratio,
    );
    let report_every = 50usize;
    let mut tokens_seen = step * args.batch_size * args.accumulate * args.seq_len;

    println!(
        "{steps_per_epoch} optimizer steps per epoch, {planned_steps} planned, \
         effective batch {} tokens, n-gram lr {ngram_peak_lr:.2e}",
        args.batch_size * args.accumulate * args.seq_len
    );

    for epoch in start_epoch..args.epochs {
        let mut rng = rand::rngs::StdRng::seed_from_u64(args.seed ^ epoch as u64);
        let mut order: Vec<u32> = (0..train_count as u32).collect();
        order.shuffle(&mut rng);
        let groups = order.len().div_ceil(args.batch_size * args.accumulate);
        let resume_batches = if epoch == start_epoch {
            start_batches
        } else {
            0
        };
        let mut batches_done = resume_batches;
        let mut running_loss = 0.0f32;
        let mut running_aux = 0.0f32;
        let mut running_mtp = 0.0f32;
        let mut since_report = 0usize;
        let mut epoch_tokens = 0usize;
        let epoch_start = Instant::now();
        let mut scratch: Vec<Vec<u32>> = vec![Vec::with_capacity(args.seq_len); args.batch_size];
        let mut epoch_saved = false;

        for group in order
            .chunks(args.batch_size * args.accumulate)
            .skip(resume_batches)
        {
            let step_start = Instant::now();
            model.zero_grad();
            let mut group_lm = 0.0f32;
            let mut group_aux = 0.0f32;
            let mut group_mtp = 0.0f32;
            let mut parts = 0usize;

            for indices in group.chunks(args.batch_size) {
                for (slot, index) in scratch.iter_mut().zip(indices) {
                    tokens.sequence(*index as usize, args.seq_len, slot);
                }
                let token_batch = TokenBatch::new(&scratch[..indices.len()])?;
                if args.spark500 && args.intervals.reached_limit(step + 1) {
                    println!("sample_indices={indices:?}");
                }
                let (rows, gathered) = gather_memory(&memory, &token_batch);
                let (total, mut grad_memory) =
                    model.accumulate_step_memory(&token_batch, &gathered)?;
                if args.spark500
                    && (!total.lm_loss.is_finite()
                        || !total.auxiliary_loss.is_finite()
                        || !total.mtp_loss.is_finite()
                        || (config.mtp.is_some() && total.mtp_loss <= 0.0))
                {
                    bail!("invalid Spark 500M loss at step {step}");
                }
                // Preserve per-window lookup updates when batching windows together.
                if indices.len() > 1 {
                    for g in &mut grad_memory.data {
                        *g *= indices.len() as f32;
                    }
                }
                memory.accumulate(&rows, &grad_memory)?;
                group_lm += total.lm_loss;
                group_aux += total.auxiliary_loss;
                group_mtp += total.mtp_loss;
                parts += 1;
            }
            let lm_loss = group_lm / parts as f32;
            let aux_loss = group_aux / parts as f32;
            let mtp_loss = group_mtp / parts as f32;
            epoch_tokens += group.len() * args.seq_len;
            batches_done += 1;

            let rate = schedule.rate(step - args.schedule_start_step);
            let ngram_rate = ngram_peak_lr
                * (rate / args.learning_rate.max(f32::MIN_POSITIVE))
                    .clamp(0.0, 1.0)
                    .max(args.min_lr_ratio);
            let norm = training::step(&mut model, rate, parts, args.clip_norm)?;
            let advanced = norm.is_finite();
            if args.spark500 && !advanced {
                bail!("non-finite gradient at step {step}, restore the last verified checkpoint");
            }
            if advanced {
                step = model.optimizer_step();
                tokens_seen += group.len() * args.seq_len;
                memory.step(ngram_rate)?;
                running_loss += lm_loss;
                running_aux += aux_loss;
                running_mtp += mtp_loss;
                since_report += 1;
            } else {
                println!("step {}: gradient norm {norm}, step skipped", step + 1);
                // Clear pending n-gram gradients without applying a useful step.
                memory.discard_gradients();
            }
            let clipped = args.clip_norm > 0.0 && norm > args.clip_norm;
            let thresholds = model.depth_thresholds();
            let tau2 = thresholds.first().copied().unwrap_or(0.0);
            let tau3 = thresholds.get(1).copied().unwrap_or(0.0);
            let tok_per_sec =
                (group.len() * args.seq_len) as f64 / step_start.elapsed().as_secs_f64();
            if let Some(file) = &mut csv {
                write!(
                    file,
                    "{step},{tokens_seen},{rate:.4e},{ngram_rate:.4e},{lm_loss:.5},{aux_loss:.5},{mtp_loss:.5},{norm:.4},{},{tok_per_sec:.0},{tau2:.4},{tau3:.4}",
                    clipped as u8
                )?;
            }

            if batches_done.is_multiple_of(report_every) && since_report > 0 {
                let avg_loss = running_loss / since_report as f32;
                println!(
                    "epoch {epoch} step {step}/{end_step} loss={avg_loss:.4} ppl={:.2} aux={:.4} mtp={:.4} lr={rate:.2e} ngram_lr={ngram_rate:.2e} tau=({tau2:.3},{tau3:.3}) tok/s={:.0}",
                    avg_loss.exp(),
                    running_aux / since_report as f32,
                    running_mtp / since_report as f32,
                    epoch_tokens as f64 / epoch_start.elapsed().as_secs_f64()
                );
                running_loss = 0.0;
                running_aux = 0.0;
                running_mtp = 0.0;
                since_report = 0;
            }

            let last = batches_done == groups;
            let stop = args.intervals.stop_reason(step, run_started.elapsed());
            let (saving, evaluating) = args.intervals.due(step, advanced, last || stop.is_some());
            if saving {
                let (epochs_done, batches) = if last {
                    (epoch + 1, 0)
                } else {
                    (epoch, batches_done)
                };
                let save_start = Instant::now();
                save_checkpoint(
                    &mut model,
                    &memory,
                    &args.checkpoint,
                    &ngram_path,
                    epochs_done,
                    batches,
                )?;
                println!("save_s={:.5}", save_start.elapsed().as_secs_f64());
                epoch_saved = last;
            }
            if evaluating {
                for (name, corpus, offset, count) in &targets {
                    let eval_start = Instant::now();
                    let loss = mean_loss(&model, &memory, corpus, *offset, *count, &args)?;
                    println!("eval_s={:.5}", eval_start.elapsed().as_secs_f64());
                    println!("{name}: val_loss={loss:.4} ppl={:.2}", loss.exp());
                    if let Some(file) = &mut csv {
                        write!(file, ",{loss:.5}")?;
                    }
                }
            }
            if let Some(file) = &mut csv
                && advanced
            {
                writeln!(file)?;
                file.flush()?;
            }
            if let Some(reason) = stop {
                println!("{reason}, checkpoint saved to {}", args.checkpoint);
                return Ok(());
            }
        }

        if !epoch_saved {
            save_checkpoint(
                &mut model,
                &memory,
                &args.checkpoint,
                &ngram_path,
                epoch + 1,
                0,
            )?;
            for (name, corpus, offset, count) in &targets {
                let loss = mean_loss(&model, &memory, corpus, *offset, *count, &args)?;
                println!("{name}: val_loss={loss:.4} ppl={:.2}", loss.exp());
            }
        }
        println!(
            "epoch {epoch} done at step {step}, checkpoint saved to {}, avg tok/s={:.0}",
            args.checkpoint,
            epoch_tokens as f64 / epoch_start.elapsed().as_secs_f64()
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_requires_explicit_data_and_excludes_resume() {
        let eval = ["pretrain", "--eval-only", "--val-tokens", "heldout.u16"];
        assert!(Args::try_parse_from(eval).unwrap().eval_only);
        assert!(Args::try_parse_from(["pretrain", "--eval-only"]).is_err());
        assert!(Args::try_parse_from(eval.into_iter().chain(["--resume"])).is_err());
    }

    #[test]
    fn mtp_is_opt_in_for_the_original_trainer() {
        let base = ["pretrain", "--tokens", "unused.u16"];
        assert!(!Args::try_parse_from(base).unwrap().spark500);
        assert!(Args::try_parse_from(base.into_iter().chain(["--mtp-depth", "1"])).is_err());
        assert!(
            Args::try_parse_from(base.into_iter().chain(["--spark500", "--mtp-depth", "3"]))
                .is_err()
        );
        assert!(
            Args::try_parse_from(base.into_iter().chain(["--spark500", "--mtp-depth", "1"]))
                .is_ok()
        );
    }

    #[test]
    fn training_requires_input() {
        assert!(Args::try_parse_from(["pretrain"]).is_err());
    }
}
