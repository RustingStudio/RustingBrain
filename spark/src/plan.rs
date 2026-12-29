//! Slice offsets and lengths are positions, while the cursor is relative to
//! the shuffled list of complete windows in a single slice.
use crate::{
    run::{BATCH, SEED, TOTAL},
    tokens::TokenFile,
};
use anyhow::{Context, Result, ensure};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Slice {
    pub input: String,
    pub length: usize,
    pub start_position: usize,
    pub end_exclusive: usize,
    pub updates: usize,
    pub step_before: usize,
    pub step_after: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Cursor {
    pub step: usize,
    pub slice: usize,
    pub next_window: usize,
    /// Rebuild the same permutation on restart. There is no mutable training RNG.
    pub shuffle_seed: u64,
}

pub fn cursor(slices: &[Slice], step: usize) -> Result<Cursor> {
    ensure!(
        slices.last().is_some_and(|s| step <= s.step_after),
        "step beyond plan"
    );
    let slice = slices.partition_point(|s| s.step_after <= step);
    let next_window = slices
        .get(slice)
        .map_or(0, |s| (step - s.step_before) * (BATCH / s.length));
    Ok(Cursor {
        step,
        slice,
        next_window,
        shuffle_seed: SEED ^ slice as u64,
    })
}

pub fn order(s: &Slice, index: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..s.updates * (BATCH / s.length)).collect();
    order.shuffle(&mut StdRng::seed_from_u64(SEED ^ index as u64));
    order
}

pub fn hash_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub type Hashes = BTreeMap<String, String>;

pub fn expected() -> Hashes {
    include_str!("../plan/SHA256SUMS")
        .lines()
        .map(|line| {
            let (hash, path) = line.split_once("  ").expect("SHA256SUMS format");
            (path.to_owned(), hash.to_owned())
        })
        .collect()
}

pub fn validate(slices: &[Slice]) -> Result<()> {
    ensure!(
        slices.len() == 40 && slices[0].length == 2048 && slices[0].updates == 25000,
        "unexpected preview"
    );
    let mut end = BTreeMap::new();
    let mut step = 0;
    for (i, s) in slices.iter().enumerate() {
        ensure!(
            matches!(s.length, 2048 | 4096 | 8192) && s.input == format!("train-{}.u16", s.length),
            "invalid pack in slice {i}"
        );
        let start = end.entry(s.length).or_insert(0);
        ensure!(
            s.start_position == *start
                && s.start_position.is_multiple_of(s.length)
                && s.updates > 0
                && s.updates <= TOTAL
                && s.end_exclusive.checked_sub(*start) == Some(s.updates * BATCH)
                && s.step_before == step
                && s.step_after == step + s.updates,
            "overlap, gap or invalid bounds in slice {i}"
        );
        *start = s.end_exclusive;
        step = s.step_after;
    }
    ensure!(
        step == TOTAL
            && end == BTreeMap::from([(2048, 778240000), (4096, 122880000), (8192, 98877440)]),
        "incorrect plan totals"
    );
    Ok(())
}

pub fn plan() -> Result<Vec<Slice>> {
    // Git's autocrlf can change the bundled JSON. Never normalize private files.
    let source = include_str!("../plan/slices.json").replace("\r\n", "\n");
    ensure!(
        format!("{:x}", Sha256::digest(source.as_bytes())) == expected()["packs/slices.json"],
        "bundled plan hash mismatch"
    );
    let slices: Vec<Slice> = serde_json::from_str(&source)?;
    validate(&slices)?;
    Ok(slices)
}

pub fn verify(root: &Path, slices: &[Slice]) -> Result<Hashes> {
    let hashes = expected();
    for (path, hash) in &hashes {
        let full = root.join(path);
        ensure!(
            hash_file(&full).with_context(|| format!("reading {path}"))? == *hash,
            "SHA-256 mismatch for {path}"
        );
        if path.ends_with(".u16") {
            let tokens = TokenFile::open(&full)?;
            ensure!(
                tokens.ids().all(|id| id < 16384),
                "out-of-vocabulary ID in {path}"
            );
            if path.starts_with("packs/") {
                let name = path.trim_start_matches("packs/");
                let last = slices
                    .iter()
                    .rfind(|s| s.input == name)
                    .context("unplanned pack")?;
                ensure!(
                    tokens.len() == last.end_exclusive,
                    "unexpected pack size for {path}"
                );
            }
        }
        println!("verified {path}");
    }
    Ok(hashes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_schedule_and_restart() {
        let mut p = plan().unwrap();
        assert_eq!(cursor(&p, 24999).unwrap().next_window, 99996);
        assert_eq!(cursor(&p, 25000).unwrap().slice, 1);
        assert_eq!(cursor(&p, TOTAL).unwrap().slice, 40);
        let mut a = order(&p[0], 0);
        assert_eq!(a, order(&p[0], 0));
        a.sort_unstable();
        assert!(a.into_iter().eq(0..100000));
        p[1].start_position -= 2048;
        assert!(validate(&p).is_err());
    }
}
