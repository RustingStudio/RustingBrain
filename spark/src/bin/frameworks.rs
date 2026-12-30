//! Identical synthetic dense and Spark weights, memory features and tokens for all backends.
use anyhow::{Result, ensure};
use rusting_brain::{
    DepthPolicy, Matrix, MixerKind::*, MlaConfig, Optimizer, TokenBatch, TransformerConfig,
    TransformerLm,
};
use spark_training::{architecture, spark500};
use std::{
    io::{BufWriter, Write},
    time::Instant,
};

fn config(size: usize) -> TransformerConfig {
    match size {
        98 => {
            let mut c = TransformerConfig::default();
            c.vocab_size = 16_384;
            c.d_model = 768;
            c.n_layers = 12;
            c.n_heads = 12;
            c.n_kv_heads = 12;
            c.d_ff = 2048;
            c.mixers = vec![Attention; c.n_layers];
            c.moe_layers.clear();
            c
        }
        10 => {
            // SparkTraining/models/spark-v1-10m/architecture.rs
            let mut c = architecture::spark12();
            c.vocab_size = 8192;
            c.n_layers = 6;
            c.mixers = vec![GatedDelta, Mla, GatedDelta, Attention, GatedDelta, Mla];
            c.d_model = 256;
            c.d_ff = 640;
            c.n_heads = 4;
            c.n_kv_heads = 4;
            c.attention_window = Some(512);
            let g = c.gated_delta.as_mut().unwrap();
            g.n_heads = 4;
            g.key_dim = 32;
            g.value_dim = 96;
            g.gate_rank = 16;
            c.mla = Some(MlaConfig::new(4, 32, 32, 64, 64));
            c.looping = Some(rusting_brain::LoopConfig {
                start: 2,
                len: 2,
                count: 3,
            });
            c.mor.as_mut().unwrap().shares = vec![0.5, 0.5];
            c.mor.as_mut().unwrap().alpha = 1.;
            c.moe_passes = 3;
            c.moe_layers = vec![2, 3];
            c.moe_d_ff = 256;
            c.mtp = Some(rusting_brain::MtpConfig::new(2, Mla, 0.3));
            let mem = c.ngram_memory.as_mut().unwrap();
            mem.rows = 131072;
            mem.pad_id = 8191;
            mem.fuse_before = vec![1, 2];
            c
        }
        500 => spark500::config(),
        200 => architecture::spark12(),
        50 => {
            // SparkTraining/models/spark-v1.1-50m/architecture.rs
            let mut c = architecture::spark12();
            c.n_layers = 10;
            c.mixers = vec![
                GatedDelta, Attention, Mla, GatedDelta, Attention, GatedDelta, Attention, Mla,
                GatedDelta, Mla,
            ];
            c.d_model = 512;
            c.d_ff = 2208;
            c.n_heads = 8;
            c.n_kv_heads = 2;
            c.attention_window = Some(1024);
            c.gated_delta.as_mut().unwrap().n_heads = 4;
            c.mla = Some(MlaConfig::new(4, 64, 64, 128, 128));
            c.looping.as_mut().unwrap().start = 3;
            c.mor.as_mut().unwrap().shares = vec![0.5, 0.5];
            c.moe_passes = 3;
            let mem = c.ngram_memory.as_mut().unwrap();
            mem.rows = 234375;
            mem.fuse_before = vec![1, 3];
            c
        }
        _ => panic!("expected 10, 50, 98, 200 or 500"),
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 3, "frameworks SIZE OUTPUT_DIRECTORY");
    let size = args[1].parse()?;
    let dir = std::path::Path::new(&args[2]);
    std::fs::create_dir(dir)?;
    let mut c = config(size);
    let vocab = c.vocab_size as u32;
    let depth = c.looping.map(|l| l.count);
    let count = c.parameter_counts().total;
    ensure!(
        count
            == match size {
                10 => 10_009_592,
                50 => 50_021_280,
                98 => 97_536_768,
                200 => architecture::CORE_PARAMS,
                _ => spark500::CORE_PARAMS,
            }
    );
    // Exclude the MoE regularizers in all implementations.
    c.aux_loss_weight = 0.;
    c.router_z_loss_weight = 0.;
    std::fs::write(dir.join("config.json"), serde_json::to_string(&c)?)?;
    let mut model = TransformerLm::builder()
        .config(c)
        .optimizer(Optimizer::sgd(0.0001))
        .mixed_precision(true)
        .seed(2020)
        .build()?;
    if let Some(depth) = depth {
        model.set_depth_policy(DepthPolicy::Fixed(depth))?;
    }
    let mut file = BufWriter::new(std::fs::File::create(dir.join("weights.bin"))?);
    for p in model.params_mut() {
        let m = &p.value;
        for n in [m.rows, m.cols] {
            file.write_all(&(n as u32).to_le_bytes())?;
        }
        for x in &m.data {
            file.write_all(&x.to_le_bytes())?;
        }
    }
    file.flush()?;
    model.to_cuda(0, 10000)?;
    let ids: Vec<u32> = (0..512).map(|i| (i * 7919 + 17) % vocab).collect();
    let batch = TokenBatch::new(&[&ids])?;
    let mem = Matrix::from_vec(
        512,
        128,
        (0..512 * 128)
            .map(|i| ((i * 37 % 101) as f32 - 50.) / 500.)
            .collect(),
    );
    println!("RustingBrain {size}M params={count}");
    for trial in 0..6 {
        let start = Instant::now();
        let mut losses = vec![];
        for _ in 0..5 {
            model.zero_grad();
            let loss = if depth.is_some() {
                let (loss, grad) = model.accumulate_step_memory(&batch, &mem)?;
                ensure!(grad.data[0].is_finite());
                loss
            } else {
                model.accumulate_step(&batch)?
            };
            ensure!(loss.total().is_finite());
            losses.push(loss.total());
            model.step(1.);
        }
        model.synchronize()?;
        println!(
            "trial={trial} positions/s={:.2} losses={losses:?}",
            2560. / start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[test]
fn dense_fixture() {
    let c = config(98);
    c.validate().unwrap();
    assert_eq!(c.parameter_counts().total, 97_536_768);
    assert_eq!(c.mixers, vec![Attention; c.n_layers]);
    assert!(c.moe_layers.is_empty() && c.looping.is_none() && c.ngram_memory.is_none());
}

#[test]
fn fixture_shapes() {
    for (size, params, passes) in [
        (10, 10_009_592, 3),
        (50, 50_021_280, 2),
        (200, 199_423_328, 2),
        (500, 496_790_600, 2),
    ] {
        let c = config(size);
        c.validate().unwrap();
        assert_eq!(c.parameter_counts().total, params);
        assert_eq!(c.looping.unwrap().count, passes);
        let memory = c.ngram_memory.unwrap();
        assert_eq!(memory.tables() * memory.width, 128);
        assert_eq!(memory.fuse_before.len(), 2);
    }
}
