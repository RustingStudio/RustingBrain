//! A generation becomes visible only after all three payloads are durable
//! and verified. Readers ignore staging directories, never mix generations.
use crate::{
    parallel::Team,
    plan::{Cursor, Hashes, Slice, cursor, hash_file},
    run::{BATCH, SEED, TOTAL, rate},
    training,
};
use anyhow::{Context, Result, ensure};
use rusting_brain::{NgramMemory, Precision, TransformerConfig, TransformerLm};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

const FILES: [&str; 3] = ["model.rbw", "adam.opt", "lookup.ngram"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub architecture: TransformerConfig,
    pub inputs: Hashes,
    pub slices: Vec<Slice>,
    settings: serde_json::Value,
}

impl Run {
    pub fn new(architecture: TransformerConfig, inputs: Hashes, slices: Vec<Slice>) -> Self {
        Self {
            architecture,
            inputs,
            slices,
            settings: serde_json::json!({
                "version":1,"seed":SEED,"rng":"rand-0.8 StdRng, seed XOR slice, Fisher-Yates",
                "positions":BATCH,"steps":TOTAL,"adamw":[0.9,0.95,0.1,1e-8],"clip":1,
                "mixed":true,"moments":"fp32","z_loss":1e-4,"warmup":1000,
                "peak":2e-4,"floor":0.1,"lookup_lr_multiplier":5,
                "routing":"spark12 direct, snapshot per update, commit per window"
            }),
        }
    }
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    run: Run,
    next: Cursor,
    depth_updates: usize,
    thresholds: Vec<f32>,
    files: Hashes,
}

fn name(step: usize) -> String {
    format!("step-{step:08}")
}

fn generations(root: &Path) -> Result<Vec<usize>> {
    let mut steps = Vec::new();
    if root.exists() {
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let n = entry.file_name();
            if let Some(step) = n
                .to_str()
                .and_then(|s| s.strip_prefix("step-"))
                .and_then(|s| s.parse::<usize>().ok())
            {
                ensure!(
                    n == std::ffi::OsStr::new(&name(step)) && entry.file_type()?.is_dir(),
                    "invalid checkpoint entry"
                );
                steps.push(step);
            }
        }
    }
    steps.sort_unstable();
    Ok(steps)
}

pub fn latest(root: &Path) -> Result<Option<usize>> {
    Ok(generations(root)?.pop())
}

fn verify(dir: &Path, run: &Run, step: usize) -> Result<Manifest> {
    let manifest: Manifest = serde_json::from_reader(File::open(dir.join("manifest.json"))?)?;
    ensure!(
        &manifest.run == run && manifest.next == cursor(&run.slices, step)?,
        "run settings, hashes or cursor mismatch"
    );
    ensure!(
        manifest.files.len() == FILES.len(),
        "incomplete checkpoint inventory"
    );
    for file in FILES {
        ensure!(
            manifest.files.get(file) == Some(&hash_file(&dir.join(file))?),
            "checkpoint checksum mismatch for {file}"
        );
    }
    Ok(manifest)
}

pub fn save(root: &Path, team: &Team, memory: &NgramMemory, run: &Run) -> Result<()> {
    let step = team.step();
    let next = cursor(&run.slices, step)?;
    let older = generations(root)?;
    ensure!(
        older.last().is_none_or(|&prev| prev < step),
        "generation already exists"
    );
    fs::create_dir_all(root)?;
    let dir = root.join(format!(
        ".pending-{}-{step}-{}",
        std::process::id(),
        rand::random::<u64>()
    ));
    fs::create_dir(&dir)?;
    let staging = dir.clone();
    let (depth_updates, thresholds) = team.primary(move |model| {
        ensure!(step == model.optimizer_step(), "worker step mismatch");
        model.save_bin(staging.join(FILES[0]), Precision::F32)?;
        model.save_optimizer_state(staging.join(FILES[1]))?;
        Ok((model.depth_updates(), model.depth_thresholds().to_vec()))
    })?;
    memory.save(&dir.join(FILES[2]))?;
    let mut files = Hashes::new();
    for file in FILES {
        let path = dir.join(file);
        File::options().write(true).open(&path)?.sync_all()?;
        files.insert(file.to_owned(), hash_file(&path)?);
    }
    let manifest = Manifest {
        run: run.clone(),
        next,
        depth_updates,
        thresholds,
        files,
    };
    let mut out = File::create(dir.join("manifest.json"))?;
    out.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
    out.sync_all()?;
    drop(out);
    ensure!(
        verify(&dir, run, step)? == manifest,
        "generation verification failed"
    );
    sync_dir(&dir)?;
    fs::rename(&dir, root.join(name(step)))?;
    sync_dir(root)?;
    // Retain the previous complete generation. Only prune this run's own
    // payload names, never recursively delete an arbitrary directory.
    for old in older.iter().rev().skip(1) {
        let path = root.join(name(*old));
        let meta = path.join("manifest.json");
        if let Ok(bytes) = fs::read(&meta)
            && let Ok(m) = serde_json::from_slice::<Manifest>(&bytes)
            && &m.run == run
            && m.next.step == *old
        {
            let tomb = root.join(format!(".retired-{}-{old}", std::process::id()));
            fs::rename(&path, &tomb)?;
            for file in FILES.into_iter().chain(["manifest.json"]) {
                fs::remove_file(tomb.join(file))?;
            }
            fs::remove_dir(tomb)?;
        }
    }
    Ok(())
}

fn sync_dir(_path: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(_path)?.sync_all()?;
    Ok(())
}

pub fn load(root: &Path, run: &Run) -> Result<(TransformerLm, NgramMemory, Cursor)> {
    let step = latest(root)?.context("no published generation")?;
    let dir: PathBuf = root.join(name(step));
    let manifest = verify(&dir, run, step)?;
    let mut model = TransformerLm::load_bin(dir.join(FILES[0]))?;
    ensure!(
        model.config == run.architecture
            && model.optimizer_step() == step
            && model.depth_updates() == manifest.depth_updates
            && model.depth_thresholds() == manifest.thresholds,
        "checkpoint architecture, step or routing mismatch"
    );
    let expected = training::optimizer("adamw", rate(step.saturating_sub(1)), 0.1, 0.95);
    ensure!(
        step == 0 || model.optimizer == expected,
        "checkpoint optimizer settings mismatch"
    );
    model.load_optimizer_state(dir.join(FILES[1]))?;
    ensure!(model.optimizer_step() == step, "optimizer step mismatch");
    model.set_mixed_precision(true);
    model.set_z_loss(1e-4);
    let memory = NgramMemory::load(&dir.join(FILES[2]))?;
    model.check_ngram_memory(&memory)?;
    Ok((model, memory, manifest.next))
}
