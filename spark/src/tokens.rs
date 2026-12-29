//! A pre-tokenized corpus held on disk and read through the page cache.
//!
//! Token ids are `u16`. A 32000-entry vocabulary fits, the file is half the
//! size of a `u32` one, and nothing stays resident: the kernel pages in the
//! windows the training loop actually touches and evicts the rest. The
//! alternative, a `Vec<Vec<u32>>` built at startup, costs one heap allocation
//! per sequence and measured 2.78 GB for a 368M-token corpus, which puts any
//! target past a few billion tokens out of reach of 32 GB of RAM.

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

pub struct TokenFile {
    map: Mmap,
    /// Tokens skipped before the first window (`path@offset`).
    offset: usize,
    end: usize,
}

impl TokenFile {
    /// `spec` is a path, or `path@offset` to skip `offset` tokens before the
    /// first window. A second pass over a file at `@1024` sees every window
    /// shifted by 1,024 tokens, so no window of the first pass repeats.
    pub fn open(spec: impl AsRef<Path>) -> Result<Self> {
        let spec = spec.as_ref();
        let text = spec.to_string_lossy();
        let (path, offset) = match text.rsplit_once('@') {
            Some((path, n)) if n.parse::<usize>().is_ok() => (Path::new(path), n.parse()?),
            _ => (spec, 0),
        };
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let length = file.metadata()?.len();
        if length % 2 != 0 {
            bail!(
                "{} holds {length} bytes, which is not a whole number of u16 ids",
                path.display()
            );
        }

        // SAFETY: the input must remain immutable while mapped. The packer
        // publishes complete files and refuses to overwrite an existing one.
        let map = unsafe { Mmap::map(&file)? };
        let end = map.len() / 2;
        Ok(Self { map, offset, end })
    }

    /// Half-open positions in an immutable pack, bounded before permutation.
    pub fn bounded(
        path: impl AsRef<Path>,
        start: usize,
        end: usize,
        length: usize,
    ) -> Result<Self> {
        let mut file = Self::open(path)?;
        anyhow::ensure!(
            length >= 2
                && start < end
                && end <= file.end
                && start.is_multiple_of(length)
                && end.is_multiple_of(length),
            "invalid pack range"
        );
        file.offset = start;
        file.end = end;
        Ok(file)
    }

    /// Tokens after the offset.
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.offset)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every id in file order.
    pub fn ids(&self) -> impl Iterator<Item = u16> + '_ {
        self.map[self.offset.min(self.end) * 2..self.end * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
    }

    /// How many non-overlapping windows of `seq_len` tokens the file holds.
    ///
    /// A trailing remainder shorter than a full window is dropped, which keeps
    /// every batch the same shape and so lets the device reuse one allocation.
    pub fn sequences(&self, seq_len: usize) -> usize {
        if seq_len < 2 { 0 } else { self.len() / seq_len }
    }

    /// Writes window `index` into `out`, replacing whatever it held.
    ///
    /// The caller owns the buffer so that a training loop allocates once and
    /// refills it every step.
    pub fn sequence(&self, index: usize, seq_len: usize, out: &mut Vec<u32>) {
        assert!(
            index < self.sequences(seq_len),
            "window outside bounded range"
        );
        out.clear();
        let start = (self.offset + index * seq_len) * 2;
        let end = start + seq_len * 2;
        out.extend(
            self.map[start..end]
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(|pair| u32::from(u16::from_le_bytes(pair))),
        );
    }
}

/// Several token files read as one stream of sequences.
///
/// Mixing corpora is what this is for: the training loop shuffles sequence
/// indices globally every epoch, so files concatenated here interleave just as
/// well as bytes concatenated on disk - without spending the 30+ GB a physical
/// `cat` of the mix would cost. Listing the same file twice doubles its weight
/// in the mix, which is how the code/English ratio gets set.
pub struct Corpus {
    files: Vec<TokenFile>,
    /// Sequence count of each file, for the given `seq_len`, accumulated.
    /// `starts[i]` is the first global index belonging to file `i`.
    starts: Vec<usize>,
    total: usize,
    /// First global index of the FIM-eligible files, which come last.
    fim_start: usize,
}

impl Corpus {
    /// `plain` windows are never transformed; `fim` windows may be.
    pub fn open(plain: &[String], fim: &[String], seq_len: usize) -> Result<Self> {
        let files = plain
            .iter()
            .chain(fim)
            .map(TokenFile::open)
            .collect::<Result<Vec<_>>>()?;
        let mut starts = Vec::with_capacity(files.len());
        let mut total = 0;
        let mut fim_start = 0;
        for (i, file) in files.iter().enumerate() {
            if i == plain.len() {
                fim_start = total;
            }
            starts.push(total);
            total += file.sequences(seq_len);
        }
        if fim.is_empty() {
            fim_start = total;
        }
        Ok(Self {
            files,
            starts,
            total,
            fim_start,
        })
    }

    /// Whether window `index` comes from a FIM-eligible file.
    pub fn is_fim(&self, index: usize) -> bool {
        index >= self.fim_start
    }

    pub fn sequences(&self) -> usize {
        self.total
    }

    pub fn tokens(&self) -> usize {
        self.files.iter().map(TokenFile::len).sum()
    }

    pub fn sequence(&self, index: usize, seq_len: usize, out: &mut Vec<u32>) {
        // partition_point over the starts: the file whose range contains
        // `index` is the last one that begins at or before it.
        let file = self.starts.partition_point(|&start| start <= index) - 1;
        self.files[file].sequence(index - self.starts[file], seq_len, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_ids(ids: &[u16]) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for id in ids {
            file.write_all(&id.to_le_bytes()).unwrap();
        }
        file.flush().unwrap();
        file
    }

    #[test]
    fn windows_do_not_overlap_and_drop_the_remainder() {
        let file = write_ids(&[1, 2, 3, 4, 5, 6, 7]);
        let tokens = TokenFile::open(file.path()).unwrap();

        assert_eq!(tokens.len(), 7);
        // Seven ids hold three windows of two; the odd id at the end is dropped.
        assert_eq!(tokens.sequences(2), 3);

        let mut out = Vec::new();
        tokens.sequence(0, 2, &mut out);
        assert_eq!(out, vec![1, 2]);
        tokens.sequence(2, 2, &mut out);
        assert_eq!(out, vec![5, 6]);
    }

    #[test]
    fn a_window_longer_than_the_file_yields_no_sequences() {
        let file = write_ids(&[1, 2, 3]);
        let tokens = TokenFile::open(file.path()).unwrap();
        assert_eq!(tokens.sequences(8), 0);
    }

    #[test]
    fn a_corpus_reads_its_files_as_one_sequence_stream() {
        let first = write_ids(&[1, 2, 3, 4]);
        let second = write_ids(&[5, 6, 7, 8, 9, 10]);
        let paths = vec![
            first.path().display().to_string(),
            second.path().display().to_string(),
            // Listed twice: weighting a corpus up costs no extra disk.
            first.path().display().to_string(),
        ];
        let corpus = Corpus::open(&paths, &[], 2).unwrap();
        assert_eq!(corpus.sequences(), 2 + 3 + 2);
        assert_eq!(corpus.tokens(), 4 + 6 + 4);

        let mut out = Vec::new();
        corpus.sequence(0, 2, &mut out);
        assert_eq!(out, vec![1, 2]);
        // First index of the second file, and of the repeat of the first.
        corpus.sequence(2, 2, &mut out);
        assert_eq!(out, vec![5, 6]);
        corpus.sequence(5, 2, &mut out);
        assert_eq!(out, vec![1, 2]);
        corpus.sequence(6, 2, &mut out);
        assert_eq!(out, vec![3, 4]);
    }

    #[test]
    fn a_shifted_file_starts_its_windows_at_the_offset() {
        let ids: Vec<u16> = (1..=10).collect();
        let file = write_ids(&ids);
        let tokens = TokenFile::open(format!("{}@3", file.path().display())).unwrap();
        assert_eq!(tokens.len(), 7);
        assert_eq!(tokens.sequences(2), 3);
        let mut out = Vec::new();
        tokens.sequence(0, 2, &mut out);
        assert_eq!(out, vec![4, 5]);
        tokens.sequence(2, 2, &mut out);
        assert_eq!(out, vec![8, 9]);
    }

    #[test]
    fn an_offset_past_the_end_yields_no_sequences() {
        let file = write_ids(&[1, 2, 3, 4]);
        let tokens = TokenFile::open(format!("{}@9", file.path().display())).unwrap();
        assert_eq!(tokens.len(), 0);
        assert_eq!(tokens.sequences(2), 0);
    }

    #[test]
    fn fim_eligibility_follows_the_file_list() {
        let first = write_ids(&[1, 2, 3, 4]);
        let second = write_ids(&[5, 6]);
        let code = write_ids(&[7, 8, 9, 10]);
        let name = |f: &tempfile::NamedTempFile| f.path().display().to_string();
        let corpus = Corpus::open(&[name(&first), name(&second)], &[name(&code)], 2).unwrap();
        assert_eq!(corpus.sequences(), 2 + 1 + 2);
        // The first window of each file.
        assert!(!corpus.is_fim(0));
        assert!(!corpus.is_fim(2));
        assert!(corpus.is_fim(3));
        let mut out = Vec::new();
        corpus.sequence(3, 2, &mut out);
        assert_eq!(out, vec![7, 8]);
    }

    #[test]
    fn bounded_windows_never_read_the_suffix() {
        let f = write_ids(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let t = TokenFile::bounded(f.path(), 2, 6, 2).unwrap();
        assert_eq!(t.ids().collect::<Vec<_>>(), [3, 4, 5, 6]);
        assert_eq!(t.sequences(2), 2);
        let mut v = vec![];
        t.sequence(1, 2, &mut v);
        assert_eq!(v, [5, 6]);
        for (start, end) in [(0, 10), (1, 4), (2, 5), (4, 4), (6, 2)] {
            assert!(TokenFile::bounded(f.path(), start, end, 2).is_err());
        }
    }

    #[test]
    fn an_odd_byte_count_is_not_a_token_file() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&[0u8, 1, 2]).unwrap();
        file.flush().unwrap();
        assert!(TokenFile::open(file.path()).is_err());
    }
}
