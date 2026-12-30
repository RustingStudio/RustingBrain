use crate::{
    architecture::{CORE_PARAMS, LOOKUP_VALUES, spark12},
    parallel::Placement,
    training,
};
use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rusting_brain::{NgramMemory, TransformerLm};

pub const SEED: u64 = 2020;
pub const BATCH: usize = 8192;
pub const TOTAL: usize = 122070;

#[derive(clap::Args, Debug)]
pub struct Devices {
    /// One or two CUDA-visible ordinals. The first runs the entire 8K phase.
    #[arg(long, value_delimiter = ',')]
    pub devices: Vec<usize>,
    /// Windows per physical microbatch, in device order.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    pub micro: Vec<usize>,
    /// Number of leading blocks to activation-checkpoint per worker.
    #[arg(long, value_delimiter = ',', default_value = "16")]
    pub blocks: Vec<usize>,
    /// One persistent-state budget in MiB per device.
    #[arg(long, value_delimiter = ',', default_value = "10000")]
    pub budget: Vec<usize>,
    /// First worker's share of the four 2K windows.
    #[arg(long,default_value_t=2,value_parser=clap::value_parser!(u8).range(1..=3))]
    pub split: u8,
    #[arg(long,default_value="host",value_parser=["host","pipeline","bf16","nccl"])]
    pub transport: String,
    #[arg(long, default_value_t = 180)]
    pub timeout: u64,
}

impl Devices {
    pub fn first(&self, length: usize) -> usize {
        if self.devices.len() == 1 {
            BATCH / length
        } else if length == 2048 {
            self.split as usize
        } else {
            1
        }
    }

    pub fn placements(&self) -> Result<Vec<Placement>> {
        let n = self.devices.len();
        ensure!(
            (1..=2).contains(&n) && (n == 1 || self.devices[0] != self.devices[1]),
            "expected one or two distinct devices"
        );
        ensure!(
            self.timeout > 0
                && [self.micro.len(), self.blocks.len(), self.budget.len()]
                    .iter()
                    .all(|&l| l == 1 || l == n),
            "provide one setting or one per GPU"
        );
        ensure!(
            self.transport == "host"
                || (n == 2
                    && (matches!(self.transport.as_str(), "pipeline" | "bf16")
                        || (self.transport == "nccl" && cfg!(feature = "nccl")))),
            "pipeline and bf16 require two devices, nccl also requires --features nccl"
        );
        #[cfg(feature = "nccl")]
        ensure!(
            self.transport != "nccl" || rusting_brain::multi_gpu::nccl::available(),
            "NCCL library unavailable"
        );
        let mut placements = Vec::new();
        for (i, &id) in self.devices.iter().enumerate() {
            let at = |v: &Vec<usize>| v[i % v.len()];
            let p = Placement {
                device: Some(id),
                micro: at(&self.micro),
                blocks: at(&self.blocks),
                budget: at(&self.budget),
            };
            ensure!(
                (1..=4).contains(&p.micro)
                    && p.blocks <= 16
                    && p.budget >= (CORE_PARAMS * 16).div_ceil(1 << 20),
                "invalid microbatch, checkpoint count or persistent budget"
            );
            #[cfg(feature = "cuda")]
            println!(
                "{} micro={} checkpoint={} budget={} MiB",
                rusting_brain::multi_gpu::describe(id)?,
                p.micro,
                p.blocks,
                p.budget
            );
            placements.push(p);
        }
        ensure!(cfg!(feature = "cuda"), "build with --features cuda");
        println!(
            "SparkV1.2 core={CORE_PARAMS} lookup={LOOKUP_VALUES} tied=16384 EOS=16379 mixed=true AdamW FP32 beta=(0.9,0.95) decay=0.1 clip=1 batch={BATCH} seed={SEED} warmup=1000 peak=2e-4 floor=0.1 steps={TOTAL} lookup_lr=5x transport={}",
            self.transport
        );
        Ok(placements)
    }
}

pub fn initial() -> Result<(TransformerLm, NgramMemory)> {
    let c = spark12();
    let memory = NgramMemory::new(c.ngram_memory.clone().unwrap(), c.vocab_size)?;
    let model = TransformerLm::builder()
        .config(c)
        .aux_loss_weight(0.01)
        .router_z_loss_weight(0.001)
        .z_loss(1e-4)
        .mixed_precision(true)
        .optimizer(training::optimizer("adamw", 2e-4, 0.1, 0.95))
        .seed(SEED)
        .build()?;
    ensure!(
        model.parameter_counts().total == CORE_PARAMS
            && memory.total_rows() * memory.config().width == LOOKUP_VALUES,
        "architecture mismatch"
    );
    Ok((model, memory))
}

pub fn rate(step: usize) -> f32 {
    training::schedule(2e-4, 1000, TOTAL, 0.1).rate(step)
}

pub fn synthetic(step: usize, length: usize) -> Vec<Vec<u32>> {
    let mut rng = StdRng::seed_from_u64(SEED ^ step as u64);
    (0..BATCH / length)
        .map(|_| (0..length).map(|_| rng.gen_range(0..16379)).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_schedule_across_lengths() {
        assert_eq!(rate(999), 2e-4);
        assert_eq!(rate(1000), 2e-4);
        assert!((rate(TOTAL - 1) - 2e-5).abs() < 1e-10);
        for boundary in [25000, 85000, 88000, 121470] {
            assert!(rate(boundary) <= rate(boundary - 1));
        }
    }

    #[test]
    fn strict_placement_and_whole_windows() {
        let mut d = Devices {
            devices: vec![0, 0],
            micro: vec![1],
            blocks: vec![16],
            budget: vec![10000],
            split: 3,
            transport: "host".into(),
            timeout: 30,
        };
        assert!(d.placements().is_err());
        d.devices = vec![0, 1];
        assert_eq!([2048, 4096, 8192].map(|l| d.first(l)), [3, 1, 1]);
        d.micro = vec![0, 1];
        assert!(d.placements().is_err());
        d.devices = vec![1];
        assert_eq!([2048, 4096, 8192].map(|l| d.first(l)), [4, 2, 1]);
        assert!(d.placements().is_err());
    }
}
