//! A diffusion transformer read from a GGUF file, as city96's ComfyUI-GGUF
//! writes them, in place of the safetensors a pipeline's `transformer/`
//! directory holds. [`ShardedSafeTensors::open`](super::ShardedSafeTensors::open)
//! takes a `.gguf` path and serves its tensors under the names the
//! pipelines read.
//!
//! `F32`, `F16`, `BF16` and `Q8_0` tensors are read, each widened to `f32`
//! like a safetensors tensor; the loader rounds them to its own int8 after.
//! `Q8_0` is 32 int8 values under one FP16 scale, so with `RB_Q8_GROUP=32`
//! that rounding hands back the file's own int8 values. The k-quants and the
//! other block formats are refused when the file is opened.
//!
//! ComfyUI keeps the original checkpoint's names. Qwen-Image 2.1's are the
//! diffusers ones already. Z-Image's (`lumina2`) are not: its attention is
//! one fused `qkv` and its norms, output projection, patch embedder and final
//! layer are spelled differently, so those are renamed here and `qkv` is
//! served as three row ranges of itself.

use super::{Dtype, f16_to_f32};
use crate::network::NetworkError;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const F32: u32 = 0;
const F16: u32 = 1;
const Q8_0: u32 = 8;
const BF16: u32 = 30;
const Q8_BLOCK: usize = 32;
/// An FP16 scale and 32 int8 values.
const Q8_BYTES: usize = 34;

#[derive(Clone, Debug)]
struct Entry {
    kind: u32,
    /// Outermost first, as torch lists them.
    shape: Vec<usize>,
    /// Where the bytes start, from the beginning of the file.
    start: u64,
}

impl Entry {
    fn len(&self) -> usize {
        self.shape.iter().product()
    }

    fn bytes(&self) -> usize {
        match self.kind {
            Q8_0 => self.len() / Q8_BLOCK * Q8_BYTES,
            F32 => self.len() * 4,
            _ => self.len() * 2,
        }
    }

    /// The byte count, or `None` when the shape is empty, holds a zero or
    /// overflows. Once this passes, `len` and `bytes` cannot overflow.
    fn checked_bytes(kind: u32, shape: &[usize]) -> Option<u64> {
        if shape.is_empty() || shape.contains(&0) {
            return None;
        }
        let len = shape
            .iter()
            .try_fold(1usize, |all, &size| all.checked_mul(size))?;
        let bytes = match kind {
            Q8_0 => (len / Q8_BLOCK).checked_mul(Q8_BYTES)?,
            F32 => len.checked_mul(4)?,
            _ => len.checked_mul(2)?,
        };
        // The values are widened to f32 in memory.
        len.checked_mul(4)?;
        u64::try_from(bytes).ok()
    }
}

#[derive(Debug)]
pub(super) struct GgufDit {
    file: File,
    path: PathBuf,
    tensors: BTreeMap<String, Entry>,
}

fn bad(path: &Path, what: impl std::fmt::Display) -> NetworkError {
    NetworkError::InvalidDataset(format!("{}: {what}", path.display()))
}

struct Header<R> {
    reader: R,
    /// The file's size, which caps any count read from it.
    size: u64,
}

impl<R: Read> Header<R> {
    fn u32(&mut self) -> std::io::Result<u32> {
        let mut bytes = [0; 4];
        self.reader.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> std::io::Result<u64> {
        let mut bytes = [0; 8];
        self.reader.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn string(&mut self) -> std::io::Result<String> {
        let len = self.u64()?;
        if len > 1 << 20 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let mut bytes = vec![0; len as usize];
        self.reader.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| std::io::ErrorKind::InvalidData.into())
    }

    /// One metadata value: a string, an integer list as integers, and
    /// anything else read past.
    fn value(&mut self, kind: u32) -> std::io::Result<Value> {
        let size = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => return self.string().map(Value::Str),
            9 => {
                let (kind, count) = (self.u32()?, self.u64()?);
                // Every item takes at least one byte; nested arrays are refused.
                if kind == 9 || count > self.size {
                    return Err(std::io::ErrorKind::InvalidData.into());
                }
                let mut items = Vec::new();
                for _ in 0..count {
                    if let Value::Int(item) = self.value(kind)? {
                        items.push(item);
                    }
                }
                return Ok(Value::Ints(items));
            }
            _ => return Err(std::io::ErrorKind::InvalidData.into()),
        };
        let mut bytes = [0; 8];
        self.reader.read_exact(&mut bytes[..size])?;
        let int = u64::from_le_bytes(bytes);
        Ok(match kind {
            // Signed ints keep their sign for a shape's sake; floats are skipped.
            1 => Value::Int(bytes[0] as i8 as i64),
            3 => Value::Int(int as u16 as i16 as i64),
            5 => Value::Int(int as u32 as i32 as i64),
            6 | 12 => Value::Other,
            _ => Value::Int(int as i64),
        })
    }
}

enum Value {
    Int(i64),
    Ints(Vec<i64>),
    Str(String),
    Other,
}

/// The diffusers names, and row ranges, a Z-Image (`lumina2`) tensor is
/// served under.
fn lumina2_names(name: &str) -> Vec<String> {
    if let Some(block) = name.strip_suffix(".attention.qkv.weight") {
        return ["to_q", "to_k", "to_v"]
            .map(|part| format!("{block}.attention.{part}.weight"))
            .to_vec();
    }
    let renamed = name
        .replace(".attention.out.", ".attention.to_out.0.")
        .replace(".attention.q_norm.", ".attention.norm_q.")
        .replace(".attention.k_norm.", ".attention.norm_k.");
    // Z-Image-Turbo's patch is 2 and its frame patch 1, which is the key
    // diffusers files these two under.
    let renamed = match renamed.split_once('.') {
        Some(("x_embedder", rest)) => format!("all_x_embedder.2-1.{rest}"),
        Some(("final_layer", rest)) => format!("all_final_layer.2-1.{rest}"),
        _ => renamed,
    };
    vec![renamed]
}

impl GgufDit {
    pub(super) fn open(path: &Path) -> Result<Self, NetworkError> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut header = Header {
            reader: BufReader::new(&mut file),
            size,
        };
        let mut magic = [0; 4];
        header.reader.read_exact(&mut magic)?;
        let version = header.u32()?;
        if &magic != b"GGUF" || !(2..=3).contains(&version) {
            return Err(bad(path, "not a GGUF file of version 2 or 3"));
        }
        let (count, pairs) = (header.u64()?, header.u64()?);
        if count > size || pairs > size {
            return Err(bad(path, "counts more entries than the file has bytes"));
        }
        let mut architecture = String::new();
        let mut alignment = 32;
        let mut original_shapes = BTreeMap::new();
        for _ in 0..pairs {
            let key = header.string()?;
            let kind = header.u32()?;
            match (key.as_str(), header.value(kind)?) {
                ("general.architecture", Value::Str(name)) => architecture = name,
                ("general.alignment", Value::Int(align)) => {
                    alignment = u64::try_from(align)
                        .ok()
                        .filter(|align| align.is_power_of_two() && *align <= 1 << 20)
                        .ok_or_else(|| bad(path, format!("alignment {align}")))?;
                }
                (key, Value::Ints(shape)) if key.starts_with("comfy.gguf.orig_shape.") => {
                    let name = key.trim_start_matches("comfy.gguf.orig_shape.").to_string();
                    original_shapes.insert(name, shape);
                }
                _ => {}
            }
        }

        let mut infos = Vec::new();
        for _ in 0..count {
            let name = header.string()?;
            let dims = header.u32()?;
            if dims > 8 {
                return Err(bad(path, format!("{name} has {dims} dimensions")));
            }
            let mut shape = (0..dims)
                .map(|_| {
                    let size = header.u64()?;
                    usize::try_from(size).map_err(|_| std::io::ErrorKind::InvalidData.into())
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            // GGUF lists the innermost dimension first.
            shape.reverse();
            let kind = header.u32()?;
            let offset = header.u64()?;
            infos.push((name, shape, kind, offset));
        }
        let at = header.reader.stream_position()?;
        let data = at
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| bad(path, "data starts past u64"))?;

        let mut tensors = BTreeMap::new();
        for (name, mut shape, kind, offset) in infos {
            if !matches!(kind, F32 | F16 | BF16 | Q8_0) {
                return Err(bad(
                    path,
                    format!("{name} is GGUF type {kind}; only F32, F16, BF16 and Q8_0 are read"),
                ));
            }
            let Some(bytes) = Entry::checked_bytes(kind, &shape) else {
                return Err(bad(path, format!("{name} has the shape {shape:?}")));
            };
            let inner = shape[shape.len() - 1];
            if kind == Q8_0 && inner % Q8_BLOCK != 0 {
                return Err(bad(
                    path,
                    format!("{name} has rows that are not whole Q8_0 blocks"),
                ));
            }
            if let Some(original) = original_shapes.get(&name) {
                let original = original
                    .iter()
                    .map(|&size| usize::try_from(size).ok().filter(|&size| size > 0))
                    .collect::<Option<Vec<usize>>>();
                let product = |shape: &[usize]| {
                    shape
                        .iter()
                        .try_fold(1usize, |all, &size| all.checked_mul(size))
                };
                match original {
                    Some(original)
                        if !original.is_empty() && product(&original) == product(&shape) =>
                    {
                        shape = original
                    }
                    _ => return Err(bad(path, format!("{name} has a bad original shape"))),
                }
            }
            let end = |start: &u64| start.checked_add(bytes).is_some_and(|end| end <= size);
            let Some(start) = data.checked_add(offset).filter(end) else {
                return Err(bad(path, format!("{name} runs past the end of the file")));
            };
            let entry = Entry { kind, shape, start };
            let name = name
                .strip_prefix("model.diffusion_model.")
                .unwrap_or(&name)
                .to_string();
            let names = match architecture.as_str() {
                "lumina2" => lumina2_names(&name),
                _ => vec![name],
            };
            // A fused tensor is served as equal row ranges, one per name.
            let parts = names.len();
            let rows = entry.shape[0];
            if !rows.is_multiple_of(parts) || (parts > 1 && entry.shape.len() < 2) {
                return Err(bad(path, format!("{} does not split in {parts}", names[0])));
            }
            let mut part = entry.clone();
            part.shape[0] = rows / parts;
            let part_bytes = part.bytes() as u64;
            for (index, name) in names.into_iter().enumerate() {
                let start = entry.start + index as u64 * part_bytes;
                tensors.insert(
                    name,
                    Entry {
                        start,
                        ..part.clone()
                    },
                );
            }
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            tensors,
        })
    }

    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub(super) fn len(&self, name: &str) -> Option<usize> {
        self.tensors.get(name).map(Entry::len)
    }

    pub(super) fn tensor(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>), NetworkError> {
        let entry = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| bad(&self.path, format!("no tensor named {name}")))?;
        let mut bytes = vec![0u8; entry.bytes()];
        self.file.seek(SeekFrom::Start(entry.start))?;
        self.file.read_exact(&mut bytes)?;
        let mut values = vec![0f32; entry.len()];
        let two = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
        match entry.kind {
            Q8_0 => values
                .par_chunks_mut(Q8_BLOCK)
                .zip(bytes.par_chunks(Q8_BYTES))
                .for_each(|(out, block)| {
                    let scale = f16_to_f32(two(block));
                    for (value, &q) in out.iter_mut().zip(&block[2..]) {
                        *value = q as i8 as f32 * scale;
                    }
                }),
            kind => {
                let dtype = match kind {
                    F32 => Dtype::F32,
                    F16 => Dtype::F16,
                    _ => Dtype::Bf16,
                };
                let size = dtype.size();
                values
                    .par_chunks_mut(4096)
                    .zip(bytes.par_chunks(4096 * size))
                    .for_each(|(out, source)| {
                        for (value, element) in out.iter_mut().zip(source.chunks_exact(size)) {
                            *value = dtype.read(element);
                        }
                    });
            }
        }
        Ok((values, entry.shape))
    }
}

#[cfg(test)]
mod tests {
    use super::super::ShardedSafeTensors;
    use std::io::Write;

    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }

    /// A tiny lumina2 GGUF: a fused 3x32 `qkv` in Q8_0, a 2-value BF16 norm
    /// and a 2x2 F16 `x_embedder`, with ComfyUI's prefix on one name.
    fn tiny() -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(3u64.to_le_bytes()); // tensors
        out.extend(2u64.to_le_bytes()); // metadata
        string(&mut out, "general.architecture");
        out.extend(8u32.to_le_bytes());
        string(&mut out, "lumina2");
        string(&mut out, "comfy.gguf.orig_shape.x_embedder.weight");
        out.extend(9u32.to_le_bytes());
        out.extend(4u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        out.extend(2u32.to_le_bytes());
        out.extend(2u32.to_le_bytes());

        // name, dims innermost first, type, offset into the data
        let infos: [(&str, &[u64], u32, u64); 3] = [
            (
                "model.diffusion_model.layers.0.attention.qkv.weight",
                &[32, 3],
                8,
                0,
            ),
            ("layers.0.attention.q_norm.weight", &[2], 30, 128),
            ("x_embedder.weight", &[2, 2], 1, 160),
        ];
        for (name, dims, kind, offset) in infos {
            string(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            for dim in dims {
                out.extend(dim.to_le_bytes());
            }
            out.extend(kind.to_le_bytes());
            out.extend(offset.to_le_bytes());
        }
        out.resize(out.len().div_ceil(32) * 32, 0);

        let mut data = Vec::new();
        // Row r is (r + 1) * 0.5 * [0, 1, ..., 31] - 16; scale 0.5 * (r + 1).
        for row in 0..3u16 {
            let scale = 0x3800 + 0x400 * row; // 0.5, 1.0, 2.0 in FP16
            data.extend(scale.to_le_bytes());
            data.extend((0..32).map(|q: i32| (q - 16) as i8 as u8));
        }
        data.resize(128, 0);
        data.extend(0x3f80u16.to_le_bytes()); // 1.0 in BF16
        data.extend(0xc000u16.to_le_bytes()); // -2.0
        data.resize(160, 0);
        for half in [0x3c00u16, 0x4000, 0x4200, 0x4400] {
            data.extend(half.to_le_bytes()); // 1, 2, 3, 4 in FP16
        }
        out.extend(data);
        out
    }

    #[test]
    fn a_comfyui_lumina2_gguf_reads_under_diffusers_names() {
        let dir = std::env::temp_dir().join(format!("rb-gguf-dit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&tiny())
            .unwrap();

        let mut file = ShardedSafeTensors::open(&path).unwrap();
        let names: Vec<_> = file.names().map(str::to_owned).collect();
        assert_eq!(
            names,
            [
                "all_x_embedder.2-1.weight",
                "layers.0.attention.norm_q.weight",
                "layers.0.attention.to_k.weight",
                "layers.0.attention.to_q.weight",
                "layers.0.attention.to_v.weight",
            ]
        );
        for (part, scale) in [("to_q", 0.5), ("to_k", 1.0), ("to_v", 2.0)] {
            let (values, shape) = file
                .tensor(&format!("layers.0.attention.{part}.weight"))
                .unwrap();
            assert_eq!(shape, [1, 32]);
            let want: Vec<f32> = (0..32).map(|q| (q - 16) as f32 * scale).collect();
            assert_eq!(values, want, "{part}");
        }
        let (norm, shape) = file.tensor("layers.0.attention.norm_q.weight").unwrap();
        assert_eq!((norm, shape), (vec![1.0, -2.0], vec![2]));
        let matrix = file.matrix("all_x_embedder.2-1.weight").unwrap();
        assert_eq!((matrix.rows, matrix.cols), (2, 2));
        assert_eq!(matrix.data, [1.0, 2.0, 3.0, 4.0]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Opens `bytes` as a GGUF and hands back the error it must give.
    fn refused(bytes: Vec<u8>, tag: &str) -> String {
        let path = std::env::temp_dir().join(format!("rb-gguf-{tag}-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let error = ShardedSafeTensors::open(&path).unwrap_err().to_string();
        std::fs::remove_file(&path).unwrap();
        error
    }

    #[test]
    fn a_malformed_gguf_is_an_error_not_a_panic() {
        let name = b"x_embedder.weight";
        // The tensor info's first dimension, past the name and the dimension count.
        let dims_at = |bytes: &[u8]| {
            bytes.windows(name.len()).rposition(|w| w == name).unwrap() + name.len() + 4
        };
        // A shape whose element count overflows usize.
        let mut bytes = tiny();
        let at = dims_at(&bytes);
        bytes[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        bytes[at + 8..at + 16].copy_from_slice(&u64::MAX.to_le_bytes());
        let error = refused(bytes, "ovf");
        assert!(error.contains("has the shape"), "{error}");
        // A zero dimension.
        let mut bytes = tiny();
        let at = dims_at(&bytes);
        bytes[at..at + 8].copy_from_slice(&0u64.to_le_bytes());
        let error = refused(bytes, "zero");
        assert!(error.contains("has the shape"), "{error}");
        // An offset that wraps past u64.
        let mut bytes = tiny();
        let at = dims_at(&bytes) + 16 + 4;
        bytes[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        let error = refused(bytes, "off");
        assert!(error.contains("past the end"), "{error}");
        // An original shape that does not hold the same count.
        let key = b"orig_shape.x_embedder.weight";
        let items_at = |bytes: &[u8]| {
            bytes.windows(key.len()).position(|w| w == key).unwrap() + key.len() + 16
        };
        let mut bytes = tiny();
        let at = items_at(&bytes);
        bytes[at..at + 4].copy_from_slice(&3u32.to_le_bytes());
        let error = refused(bytes, "orig");
        assert!(error.contains("original shape"), "{error}");
        // An array that claims more items than the file has bytes.
        let mut bytes = tiny();
        let at = items_at(&bytes) - 8;
        bytes[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        refused(bytes, "arr");
        // A nested array.
        let mut bytes = tiny();
        let at = items_at(&bytes) - 12;
        bytes[at..at + 4].copy_from_slice(&9u32.to_le_bytes());
        refused(bytes, "nest");
        // An alignment that is not a power of two.
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes()); // tensors
        bytes.extend(1u64.to_le_bytes()); // metadata
        string(&mut bytes, "general.alignment");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(48u32.to_le_bytes());
        let error = refused(bytes, "align");
        assert!(error.contains("alignment 48"), "{error}");
    }

    #[test]
    fn a_k_quant_is_refused_by_name() {
        let mut bytes = tiny();
        // The BF16 norm's type field becomes Q4_K (12).
        let name = b"layers.0.attention.q_norm.weight";
        let at = bytes.windows(name.len()).position(|w| w == name).unwrap() + name.len();
        let kind = at + 4 + 8; // past the dimension count and the one dimension
        bytes[kind..kind + 4].copy_from_slice(&12u32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("rb-gguf-kq-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let error = ShardedSafeTensors::open(&path).unwrap_err().to_string();
        std::fs::remove_file(&path).unwrap();
        assert!(error.contains("GGUF type 12"), "{error}");
    }
}
