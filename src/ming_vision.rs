//! Ming-Image's vision tower: Qwen2.5-VL's ViT and the projection into the
//! Bailing language model, what an edit's picture becomes in the prompt.
//!
//! 14-pixel patches, every four neighbours merged into one row; most blocks
//! attend within 112-pixel windows, every eighth over the whole picture. The
//! merged rows go through `linear_proj` and are scaled to unit length, the
//! way `extract_image_feature` in `modeling_bailingmm2.py` hands them on.
//!
//! Host only, forward only.

use crate::conv::{Dense, FeatureMap};
use crate::matrix::Matrix;
use crate::network::NetworkError;
use crate::safetensors::ShardedSafeTensors;
use crate::text_encoder::Rotary;
use crate::transformer::Precision;
use rayon::prelude::*;

// ponytail: the one tower this has met, Ming-Image-0.2-Design's
// `vision_config`. Read it from the file if a second one shows up.
pub const PATCH: usize = 14;
const HEADS: usize = 16;
const DEPTH: usize = 32;
const FULL: [usize; 4] = [7, 15, 23, 31];
/// A window's side in merged rows (112 pixels / 2 / 14).
const WINDOW: usize = 4;
const EPS: f32 = 1e-6;
/// The pixels the image processor scales a picture to (`min_pixels` and
/// `max_pixels` of `preprocessor_config.json`).
pub const PIXELS: usize = 451_584;
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

struct Block {
    norm1: Vec<f32>,
    qkv: Dense,
    proj: Dense,
    norm2: Vec<f32>,
    gate: Dense,
    up: Dense,
    down: Dense,
}

/// The tower and `linear_proj`.
pub struct MingVision {
    patch: Dense,
    blocks: Vec<Block>,
    merge_norm: Vec<f32>,
    merge1: Dense,
    merge2: Dense,
    proj1: Dense,
    proj2: Dense,
}

fn rms(tokens: &Matrix, scale: &[f32]) -> Matrix {
    let mut out = tokens.clone();
    out.data.par_chunks_mut(tokens.cols).for_each(|row| {
        let mean = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
        let inverse = (mean + EPS).sqrt().recip();
        for (value, scale) in row.iter_mut().zip(scale) {
            *value *= inverse * scale;
        }
    });
    out
}

fn add(hidden: &mut Matrix, delta: &Matrix) {
    hidden.data.par_iter_mut().zip(&delta.data).for_each(|(v, d)| *v += d);
}

/// The `(height, width)` the image processor scales a `height x width`
/// picture to: multiples of 28 as near the aspect as rounding allows, at
/// [`PIXELS`] or just under (`smart_resize` with `min_pixels == max_pixels`).
pub fn smart_size(height: usize, width: usize) -> (usize, usize) {
    let factor = (2 * PATCH) as f64;
    let (h, w) = (height as f64, width as f64);
    let round = |v: f64| ((v / factor).round() * factor).max(factor);
    let (hb, wb) = (round(h), round(w));
    let max = PIXELS as f64;
    let (hb, wb) = if hb * wb > max {
        let beta = (h * w / max).sqrt();
        ((h / beta / factor).floor() * factor, (w / beta / factor).floor() * factor)
    } else if hb * wb < max {
        let beta = (max / (h * w)).sqrt();
        ((h * beta / factor).ceil() * factor, (w * beta / factor).ceil() * factor)
    } else {
        (hb, wb)
    };
    (hb as usize, wb as usize)
}

/// PIL's bicubic resize (`a = -0.5`, widened when shrinking), what the
/// image processor runs, on each plane of `image`.
pub fn resize(image: &FeatureMap, height: usize, width: usize) -> FeatureMap {
    let taps = |out: usize, source: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = source as f64 / out as f64;
        let stretch = scale.max(1.0);
        let support = 2.0 * stretch;
        let cubic = |x: f64| {
            let x = x.abs();
            match x {
                x if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
                x if x < 2.0 => ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0,
                _ => 0.0,
            }
        };
        (0..out)
            .map(|i| {
                let centre = (i as f64 + 0.5) * scale;
                let first = ((centre - support + 0.5).floor().max(0.0)) as usize;
                let last = ((centre + support + 0.5).floor() as usize).min(source);
                let weights: Vec<f64> =
                    (first..last).map(|x| cubic((x as f64 - centre + 0.5) / stretch)).collect();
                let total: f64 = weights.iter().sum();
                (first, weights.iter().map(|w| (w / total) as f32).collect())
            })
            .collect()
    };
    let (across, down) = (taps(width, image.width), taps(height, image.height));
    let mut out = FeatureMap::new(image.channels, height, width);
    for channel in 0..image.channels {
        let plane = image.plane(channel);
        let mut wide = vec![0.0f32; image.height * width];
        for y in 0..image.height {
            let row = &plane[y * image.width..][..image.width];
            for (x, (first, weights)) in across.iter().enumerate() {
                wide[y * width + x] = weights.iter().zip(&row[*first..]).map(|(w, v)| w * v).sum();
            }
        }
        let target = &mut out.data[channel * height * width..][..height * width];
        for (y, (first, weights)) in down.iter().enumerate() {
            for x in 0..width {
                target[y * width + x] =
                    weights.iter().enumerate().map(|(k, w)| w * wide[(first + k) * width + x]).sum();
            }
        }
    }
    out
}

/// A picture as the tower reads it: RGB in `[-1, 1]` taken to
/// [`smart_size`] and `[0, 1]`.
pub fn prepare(image: &FeatureMap) -> FeatureMap {
    let (height, width) = smart_size(image.height, image.width);
    let mut out = resize(image, height, width);
    out.data.iter_mut().for_each(|v| *v = ((*v + 1.0) / 2.0).clamp(0.0, 1.0));
    out
}

impl MingVision {
    /// Reads `vision.` and `linear_proj.` of Ming-Image's `mllm/` weights.
    pub fn read(file: &mut ShardedSafeTensors, precision: Precision) -> Result<Self, NetworkError> {
        let dense = |file: &mut ShardedSafeTensors, name: &str| crate::clip::dense(file, name, precision);
        // A still picture is the 3-D patch kernel's two frames of the same
        // picture: the two slices add up to one linear layer.
        let (kernel, shape) = file.tensor("vision.patch_embed.proj.weight")?;
        let [width, channels, frames, PATCH, PATCH] = shape[..] else {
            return Err(NetworkError::InvalidConfig(format!(
                "a {shape:?} patch embedding is not Qwen2.5-VL's"
            )));
        };
        let area = PATCH * PATCH;
        let mut weight = Matrix::new(width, channels * area);
        for (row, kernel) in kernel.chunks(channels * frames * area).enumerate() {
            for channel in 0..channels {
                for frame in 0..frames {
                    let slice = &kernel[(channel * frames + frame) * area..][..area];
                    for (sum, value) in weight.row_mut(row)[channel * area..][..area].iter_mut().zip(slice) {
                        *sum += value;
                    }
                }
            }
        }
        let blocks = (0..DEPTH)
            .map(|index| {
                let base = format!("vision.blocks.{index}");
                Ok(Block {
                    norm1: file.tensor(&format!("{base}.norm1.weight"))?.0,
                    qkv: dense(file, &format!("{base}.attn.qkv"))?,
                    proj: dense(file, &format!("{base}.attn.proj"))?,
                    norm2: file.tensor(&format!("{base}.norm2.weight"))?.0,
                    gate: dense(file, &format!("{base}.mlp.gate_proj"))?,
                    up: dense(file, &format!("{base}.mlp.up_proj"))?,
                    down: dense(file, &format!("{base}.mlp.down_proj"))?,
                })
            })
            .collect::<Result<Vec<_>, NetworkError>>()?;
        Ok(Self {
            patch: Dense::new(weight, None)?,
            blocks,
            merge_norm: file.tensor("vision.merger.ln_q.weight")?.0,
            merge1: dense(file, "vision.merger.mlp.0")?,
            merge2: dense(file, "vision.merger.mlp.2")?,
            proj1: dense(file, "linear_proj.0")?,
            proj2: dense(file, "linear_proj.2")?,
        })
    }

    /// The language model's rows for `image`, RGB in `[0, 1]` with sides that
    /// are multiples of 28: one unit-length row per 28-pixel square, in
    /// reading order.
    pub fn forward(&self, image: &FeatureMap) -> Result<Matrix, NetworkError> {
        let side = 2 * PATCH;
        let (rows, columns) = (image.height / side, image.width / side);
        if image.channels != 3
            || rows == 0
            || columns == 0
            || !image.height.is_multiple_of(side)
            || !image.width.is_multiple_of(side)
        {
            return Err(NetworkError::InvalidConfig(format!(
                "Ming's vision tower reads RGB with sides that are multiples of {side}, not {} \
                 channels at {}x{}",
                image.channels, image.width, image.height
            )));
        }
        // The tower's order: the four patches of a merged row together, the
        // merged rows in reading order.
        let order: Vec<(usize, usize)> = (0..rows)
            .flat_map(|row| (0..columns).map(move |column| (row, column)))
            .flat_map(|(row, column)| {
                [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(down, right)| (2 * row + down, 2 * column + right))
            })
            .collect();
        let mut patches = Matrix::new(order.len(), 3 * PATCH * PATCH);
        for (token, &(row, column)) in order.iter().enumerate() {
            let target = patches.row_mut(token);
            for channel in 0..3 {
                let plane = image.plane(channel);
                for y in 0..PATCH {
                    let start = (row * PATCH + y) * image.width + column * PATCH;
                    for (x, value) in plane[start..start + PATCH].iter().enumerate() {
                        target[(channel * PATCH + y) * PATCH + x] = (value - MEAN[channel]) / STD[channel];
                    }
                }
            }
        }
        let mut hidden = self.patch.forward(&patches)?;

        // Rotary positions in two axes, as Qwen3-VL's tower has them.
        let half = hidden.cols / HEADS / 2;
        let axis = half / 2;
        let (mut cos, mut sin) = (vec![0.0; order.len() * half], vec![0.0; order.len() * half]);
        for (token, &(row, column)) in order.iter().enumerate() {
            for index in 0..half {
                let frequency = 10_000f32.powf(-((index % axis * 2) as f32) / half as f32);
                let position = if index < axis { row } else { column };
                let angle = position as f32 * frequency;
                cos[token * half + index] = angle.cos();
                sin[token * half + index] = angle.sin();
            }
        }

        // The windows: WINDOW x WINDOW merged rows each, from the top left,
        // cut short at the right and bottom edges.
        let mut windows: Vec<Vec<usize>> = Vec::new();
        for top in (0..rows).step_by(WINDOW) {
            for left in (0..columns).step_by(WINDOW) {
                let mut tokens = Vec::new();
                for row in top..(top + WINDOW).min(rows) {
                    for column in left..(left + WINDOW).min(columns) {
                        let unit = row * columns + column;
                        tokens.extend(4 * unit..4 * unit + 4);
                    }
                }
                windows.push(tokens);
            }
        }
        let whole = vec![(0..order.len()).collect::<Vec<_>>()];

        for (index, block) in self.blocks.iter().enumerate() {
            let qkv = block.qkv.forward(&rms(&hidden, &block.norm1))?;
            let groups = if FULL.contains(&index) { &whole } else { &windows };
            let mut attended = Matrix::new(qkv.rows, qkv.cols / 3);
            for group in groups {
                let pick = |source: &[f32], width: usize| -> Vec<f32> {
                    group.iter().flat_map(|&t| source[t * width..(t + 1) * width].iter().copied()).collect()
                };
                let part = Matrix::from_vec(group.len(), qkv.cols, pick(&qkv.data, qkv.cols));
                let rotary = Rotary {
                    cos: pick(&cos, half),
                    sin: pick(&sin, half),
                    half,
                };
                let out = crate::qwen_vision::attention(&part, &rotary);
                for (slot, &token) in group.iter().enumerate() {
                    attended.row_mut(token).copy_from_slice(out.row(slot));
                }
            }
            add(&mut hidden, &block.proj.forward(&attended)?);
            let normed = rms(&hidden, &block.norm2);
            let mut gate = block.gate.forward(&normed)?;
            let up = block.up.forward(&normed)?;
            gate.data
                .par_iter_mut()
                .zip(&up.data)
                .for_each(|(g, u)| *g = crate::ffn::silu(*g) * u);
            add(&mut hidden, &block.down.forward(&gate)?);
        }

        let normed = rms(&hidden, &self.merge_norm);
        let wide = Matrix::from_vec(normed.rows / 4, normed.cols * 4, normed.data);
        let gelu = |mut m: Matrix| {
            m.data.par_iter_mut().for_each(|v| *v = crate::ffn::gelu_erf(*v));
            m
        };
        let merged = self.merge2.forward(&gelu(self.merge1.forward(&wide)?))?;
        let mut out = self.proj2.forward(&gelu(self.proj1.forward(&merged)?))?;
        out.data.par_chunks_mut(out.cols).for_each(|row| {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|v| *v /= norm);
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn smart_size_matches_the_image_processor() {
        // What `smart_resize` in `image_processing_bailingmm2.py` returns
        // with min = max = 451584.
        for (from, to) in [
            ((672, 672), (672, 672)),
            ((1024, 1024), (672, 672)),
            ((768, 1024), (560, 756)),
            ((1024, 768), (756, 560)),
            ((512, 512), (672, 672)),
            ((300, 900), (392, 1176)),
        ] {
            assert_eq!(super::smart_size(from.0, from.1), to, "{from:?}");
        }
    }

    #[test]
    fn resize_keeps_a_flat_picture_flat() {
        let mut image = crate::conv::FeatureMap::new(3, 30, 50);
        image.data.fill(0.25);
        let out = super::resize(&image, 56, 28);
        assert!(out.data.iter().all(|v| (v - 0.25).abs() < 1e-5));
    }
}
