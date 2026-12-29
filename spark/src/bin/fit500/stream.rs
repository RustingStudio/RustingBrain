//! Map completed updates to the next immutable windows, independent of GPU count.
use super::{BATCH, TOTAL};
use anyhow::{Result, ensure};
use spark_training::tokens::TokenFile;
use std::path::Path;

pub const POSITIONS: usize = 4_000_000_000;
pub const LENGTHS: [usize; 3] = [2048, 4096, 8192];
const SHORT: usize = 3_780_126_720;
const FULL: usize = TOTAL - 1;
const WARM: usize = 1000;

// The previous completed-group count in each stream is the entire sampler state.
pub fn cursor(step: usize) -> [usize; 3] {
    let i = step.min(FULL);
    let long = i.saturating_sub(WARM) * 13420 / (FULL - WARM);
    let eight = long * 4880 / 13420;
    [
        (i - long) * 8 + if step == TOTAL { 5 } else { 0 },
        (long - eight) * 4,
        eight * 2,
    ]
}
pub fn group(step: usize) -> (usize, usize, usize) {
    let a = cursor(step);
    let b = cursor(step + 1);
    let k = (0..3).find(|&k| a[k] != b[k]).unwrap();
    (k, a[k], b[k] - a[k])
}

pub struct Corpus {
    pub files: Vec<TokenFile>,
    ends: Vec<usize>,
}
impl Corpus {
    pub fn open(root: &Path) -> Result<Self> {
        let dir = root.join("pretrain");
        let files = LENGTHS
            .iter()
            .map(|n| TokenFile::open(dir.join(format!("train-{n}.u16"))))
            .collect::<Result<Vec<_>>>()?;
        for (k, n) in LENGTHS.iter().enumerate() {
            ensure!(files[k].len() == n * cursor(TOTAL)[k]);
        }
        let spans = std::fs::read(dir.join("train-2048.spans"))?;
        ensure!(spans.len() == 7_512_038 * 8);
        let ends: Vec<_> = spans
            .chunks_exact(8)
            .map(|p| u32::from_le_bytes(p[..4].try_into().unwrap()) as usize)
            .collect();
        ensure!(ends[0] > 0 && ends.last() == Some(&SHORT) && ends.windows(2).all(|p| p[0] < p[1]));
        Ok(Self { files, ends })
    }

    pub fn read(&self, step: usize) -> Result<Vec<Vec<u32>>> {
        let (k, first, count) = group(step);
        let n = LENGTHS[k];
        let mut docs = vec![];
        let mut ids = Vec::with_capacity(n);
        for i in first..first + count {
            self.files[k].sequence(i, n, &mut ids);
            if k != 0 {
                docs.push(ids.clone());
                continue;
            }
            // Intersect this window with every document it touches. No target can
            // cross the left edge, a document end, or the right edge.
            for span in pieces(&self.ends, i * n, &ids) {
                docs.push(span.to_vec());
            }
        }
        ensure!(docs.iter().map(Vec::len).sum::<usize>() == count * n && count * n <= BATCH);
        Ok(docs)
    }
}
fn pieces<'a>(ends: &[usize], offset: usize, ids: &'a [u32]) -> Vec<&'a [u32]> {
    let mut at = 0;
    let mut result = vec![];
    for end in &ends[ends.partition_point(|&e| e <= offset)..] {
        let next = (end - offset).min(ids.len());
        result.push(&ids[at..next]);
        at = next;
        if at == ids.len() {
            break;
        }
    }
    result
}
#[test]
fn coverage() {
    let mut windows = [0; 3];
    for step in 0..TOTAL {
        let (k, first, count) = group(step);
        assert_eq!(first, windows[k]);
        assert_eq!(count * LENGTHS[k], if step == FULL { 10240 } else { BATCH });
        windows[k] += count;
        assert_eq!(windows, cursor(step + 1));
    }
    assert_eq!(windows, [1845765, 34160, 9760]);
    assert_eq!(FULL * BATCH + 10240, POSITIONS);
}
#[test]
fn both_edges() {
    let ends = [2, 4, 5, 9, 10];
    let x = [1, 2, 3, 4, 5, 6];
    assert_eq!(pieces(&ends, 2, &x), vec![&x[..2], &x[2..3], &x[3..]]);
    assert_eq!(pieces(&ends, 3, &x), vec![&x[..1], &x[1..2], &x[2..]]);
}
