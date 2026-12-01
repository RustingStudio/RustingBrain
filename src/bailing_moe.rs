//! Bailing MoE v2 (inclusionAI's Ling 2.0 line), the language model inside
//! Ming-Image, run on the host as a prompt encoder.
//!
//! A pre-norm decoder: grouped-query attention with per-head RMS norms on the
//! queries and keys and a 3D rotary embedding on half of each head, then a
//! feed-forward that is a plain SwiGLU in the first layer and a mixture of
//! 256 small SwiGLU experts plus one shared expert in the others.
//!
//! The router scores every expert with a sigmoid, adds a learned bias, keeps
//! the best 4 of 8 groups of experts (a group scores the sum of its best two)
//! and picks the best 8 experts inside them. The weights are the unbiased
//! scores of the chosen 8, normalised to sum to one and scaled. Image patch
//! tokens have a router of their own.
//!
//! Ming only needs the hidden states, so there is no language-model head and
//! no cache: the whole prompt goes through once.

use crate::conv::Dense;
use crate::matrix::Matrix;
use crate::mmdit::attention_over;
use crate::network::NetworkError;
use crate::quantized::{Codebook, Quantized};
use crate::safetensors::ShardedSafeTensors;
use crate::text_encoder::{dense, normalize_heads, rms_norm};
use crate::transformer::Precision;
use rayon::prelude::*;
use std::path::Path;

/// The shape of the language model, from `llm_config` in Ming's
/// `config.json` (or the top level of a plain Bailing config).
#[derive(Clone, Debug, PartialEq)]
pub struct BailingConfig {
    pub vocab_size: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Channels of each head the rotary embedding turns; the rest pass.
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
    /// Layers before this one have a dense feed-forward.
    pub dense_layers: usize,
    pub experts: usize,
    pub top_k: usize,
    pub groups: usize,
    pub top_groups: usize,
    pub routed_scale: f32,
}

impl BailingConfig {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, NetworkError> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|error| NetworkError::InvalidConfig(error.to_string()))?;
        let json: serde_json::Value = serde_json::from_str(&text)
            .map_err(|error| NetworkError::InvalidConfig(error.to_string()))?;
        Self::from_json(json.get("llm_config").unwrap_or(&json))
    }

    pub fn from_json(json: &serde_json::Value) -> Result<Self, NetworkError> {
        let number = |name: &str| {
            json.get(name).and_then(|v| v.as_f64()).ok_or_else(|| {
                NetworkError::InvalidConfig(format!("Bailing config lacks {name}"))
            })
        };
        let count = |name: &str| number(name).map(|v| v as usize);
        let flag = |name: &str| json.get(name).and_then(|v| v.as_bool()).unwrap_or(false);
        // What this reader assumes rather than reads.
        if flag("use_qkv_bias") || flag("use_bias") || !flag("norm_topk_prob") {
            return Err(NetworkError::InvalidConfig(
                "Bailing with linear biases or unnormalised routing is not supported".into(),
            ));
        }
        if json.get("num_shared_experts").and_then(|v| v.as_u64()) != Some(1) {
            return Err(NetworkError::InvalidConfig(
                "Bailing reader expects one shared expert".into(),
            ));
        }
        let head_dim = count("head_dim")?;
        let rope_dim = (head_dim as f64 * number("partial_rotary_factor").unwrap_or(1.0)) as usize;
        if rope_dim != 64 {
            return Err(NetworkError::InvalidConfig(format!(
                "Bailing video rotary is laid out for 64 channels, not {rope_dim}"
            )));
        }
        Ok(Self {
            vocab_size: count("vocab_size")?,
            hidden: count("hidden_size")?,
            layers: count("num_hidden_layers")?,
            heads: count("num_attention_heads")?,
            kv_heads: count("num_key_value_heads")?,
            head_dim,
            rope_dim,
            rope_theta: number("rope_theta")? as f32,
            eps: number("rms_norm_eps")? as f32,
            dense_layers: count("first_k_dense_replace")?,
            experts: count("num_experts")?,
            top_k: count("num_experts_per_tok")?,
            groups: count("n_group")?,
            top_groups: count("topk_group")?,
            routed_scale: number("routed_scaling_factor")? as f32,
        })
    }
}

/// How the routed experts are stored. They are nearly all of the model
/// (15 of 16 billion weights), so this decides whether it fits in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertWeights {
    /// int8, one scale per row: about 15 GB.
    Q8,
    /// 4-bit on a codebook, one scale per 64 weights: about 8 GB.
    Four(Codebook),
}

/// `down(silu(gate(x)) * up(x))`.
struct SwiGlu {
    gate: Dense,
    up: Dense,
    down: Dense,
}

impl SwiGlu {
    fn read(
        file: &mut ShardedSafeTensors,
        prefix: &str,
        precision: Precision,
    ) -> Result<Self, NetworkError> {
        let mut read = |name: &str| dense(file, &format!("{prefix}.{name}"), precision);
        Ok(Self {
            gate: read("gate_proj")?,
            up: read("up_proj")?,
            down: read("down_proj")?,
        })
    }

    fn read_expert(
        file: &mut ShardedSafeTensors,
        prefix: &str,
        weights: ExpertWeights,
    ) -> Result<Self, NetworkError> {
        let mut read = |name: &str| -> Result<Dense, NetworkError> {
            let name = format!("{prefix}.{name}.weight");
            // Already rounded, in a file `write_nf4` wrote.
            if let Some(packed) = file.info(&format!("{name}.nf4")) {
                let (rows, cols) = (packed.shape[0], packed.shape[1] * 2);
                let packed = file.tensor(&format!("{name}.nf4"))?.0;
                let scales = file.tensor(&format!("{name}.nf4_scales"))?.0;
                let quantized = Quantized::from_four_bit(
                    rows,
                    cols,
                    Codebook::Nf4,
                    packed.into_iter().map(|v| v as u8).collect(),
                    scales,
                )
                .ok_or_else(|| NetworkError::InvalidDataset(format!("{name}.nf4 is damaged")))?;
                return Dense::from_quantized(quantized, None);
            }
            let weight = file.matrix(&name)?;
            let quantized = match weights {
                ExpertWeights::Q8 => Quantized::from_matrix(&weight),
                ExpertWeights::Four(codebook) => Quantized::from_matrix_4bit(&weight, codebook),
            };
            Dense::from_quantized(quantized, None)
        };
        Ok(Self {
            gate: read("gate_proj")?,
            up: read("up_proj")?,
            down: read("down_proj")?,
        })
    }

    fn forward(&self, x: &Matrix) -> Result<Matrix, NetworkError> {
        let mut gate = self.gate.forward(x)?;
        let up = self.up.forward(x)?;
        gate.data
            .par_iter_mut()
            .zip(&up.data)
            .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
        self.down.forward(&gate)
    }
}

/// One router: an `f32` scoring matrix and the bias added for selection.
struct Router {
    weight: Matrix,
    bias: Vec<f32>,
}

impl Router {
    fn read(file: &mut ShardedSafeTensors, prefix: &str) -> Result<Self, NetworkError> {
        Ok(Self {
            weight: file.matrix(&format!("{prefix}.weight"))?,
            bias: file.tensor(&format!("{prefix}.expert_bias"))?.0,
        })
    }

    /// The chosen experts and their weights, one list per row of `x`.
    fn route(&self, x: &Matrix, config: &BailingConfig) -> Vec<Vec<(usize, f32)>> {
        let mut logits = Matrix::new(x.rows, self.weight.rows);
        x.dot_rhs_transposed(&self.weight, &mut logits);
        let size = config.experts / config.groups;
        logits
            .data
            .par_chunks(self.weight.rows)
            .map(|logits| {
                let scores: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
                let biased: Vec<f32> = scores.iter().zip(&self.bias).map(|(s, b)| s + b).collect();
                let mut groups: Vec<(usize, f32)> = biased
                    .chunks(size)
                    .map(|group| {
                        let mut sorted = group.to_vec();
                        sorted.sort_by(|a, b| b.total_cmp(a));
                        sorted[0] + sorted[1]
                    })
                    .enumerate()
                    .collect();
                groups.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut candidates: Vec<usize> = groups[..config.top_groups]
                    .iter()
                    .flat_map(|(group, _)| group * size..(group + 1) * size)
                    .collect();
                candidates.sort_by(|a, b| biased[*b].total_cmp(&biased[*a]));
                candidates.truncate(config.top_k);
                let total = candidates.iter().map(|e| scores[*e]).sum::<f32>() + 1e-20;
                candidates
                    .into_iter()
                    .map(|e| (e, scores[e] / total * config.routed_scale))
                    .collect()
            })
            .collect()
    }
}

enum FeedForward {
    Dense(SwiGlu),
    Moe {
        router: Router,
        image_router: Router,
        experts: Vec<SwiGlu>,
        shared: SwiGlu,
    },
}

/// One decoder layer.
pub struct BailingLayer {
    input_norm: Vec<f32>,
    qkv: Dense,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Dense,
    post_norm: Vec<f32>,
    ffn: FeedForward,
}

impl BailingLayer {
    /// Reads layer `index` under `prefix` (`model.model.layers` in Ming's
    /// `mllm/`): attention and the dense and shared feed-forwards at
    /// `precision`, the routed experts as `experts`, the routers `f32`.
    pub fn read(
        file: &mut ShardedSafeTensors,
        prefix: &str,
        index: usize,
        config: &BailingConfig,
        precision: Precision,
        experts: ExpertWeights,
    ) -> Result<Self, NetworkError> {
        let p = format!("{prefix}.{index}");
        let mut vector = |name: &str| file.tensor(&format!("{p}.{name}")).map(|(v, _)| v);
        let input_norm = vector("input_layernorm.weight")?;
        let q_norm = vector("attention.q_norm.weight")?;
        let k_norm = vector("attention.k_norm.weight")?;
        let post_norm = vector("post_attention_layernorm.weight")?;
        let qkv = dense(file, &format!("{p}.attention.query_key_value"), precision)?;
        let out = dense(file, &format!("{p}.attention.dense"), precision)?;
        let ffn = if index < config.dense_layers {
            FeedForward::Dense(SwiGlu::read(file, &format!("{p}.mlp"), precision)?)
        } else {
            FeedForward::Moe {
                router: Router::read(file, &format!("{p}.mlp.gate"))?,
                image_router: Router::read(file, &format!("{p}.mlp.image_gate"))?,
                experts: (0..config.experts)
                    .map(|e| SwiGlu::read_expert(file, &format!("{p}.mlp.experts.{e}"), experts))
                    .collect::<Result<_, _>>()?,
                shared: SwiGlu::read(file, &format!("{p}.mlp.shared_experts"), precision)?,
            }
        };
        Ok(Self {
            input_norm,
            qkv,
            q_norm,
            k_norm,
            out,
            post_norm,
            ffn,
        })
    }

    /// The experts each row of `x` (the post-attention-norm states) goes to,
    /// image patch rows through their own router. `None` for a dense layer.
    fn routes(
        &self,
        x: &Matrix,
        image: &[bool],
        config: &BailingConfig,
    ) -> Option<Vec<Vec<(usize, f32)>>> {
        let FeedForward::Moe {
            router,
            image_router,
            ..
        } = &self.ffn
        else {
            return None;
        };
        let text = router.route(x, config);
        let patch = image_router.route(x, config);
        Some(
            text.into_iter()
                .zip(patch)
                .zip(image)
                .map(|((text, patch), image)| if *image { patch } else { text })
                .collect(),
        )
    }

    /// `h + attention(norm(h))`, then the same with the feed-forward.
    pub fn forward(
        &self,
        hidden: &Matrix,
        rope: &Rope,
        image: &[bool],
        config: &BailingConfig,
    ) -> Result<Matrix, NetworkError> {
        self.forward_routed(hidden, rope, image, config).map(|(out, _)| out)
    }

    /// [`BailingLayer::forward`], and the experts each row went to (sorted;
    /// empty for a dense layer).
    pub fn forward_routed(
        &self,
        hidden: &Matrix,
        rope: &Rope,
        image: &[bool],
        config: &BailingConfig,
    ) -> Result<(Matrix, Vec<Vec<usize>>), NetworkError> {
        let (heads, kv, d) = (config.heads, config.kv_heads, config.head_dim);
        let qkv = self.qkv.forward(&rms_norm(hidden, &self.input_norm, config.eps))?;
        let split = |from: usize, width: usize| {
            let mut part = Matrix::new(qkv.rows, width * d);
            for (target, row) in part.data.chunks_mut(width * d).zip(qkv.data.chunks(qkv.cols)) {
                target.copy_from_slice(&row[from * d..(from + width) * d]);
            }
            part
        };
        let (mut q, mut k, v) = (split(0, heads), split(heads, kv), split(heads + kv, kv));
        normalize_heads(&mut q, &self.q_norm, config.eps);
        normalize_heads(&mut k, &self.k_norm, config.eps);
        rope.apply(&mut q, d);
        rope.apply(&mut k, d);
        let attended = attention_over(&q, &k, &v, heads, kv, true, k.rows);
        let mut hidden = add(hidden, &self.out.forward(&attended)?);

        let x = rms_norm(&hidden, &self.post_norm, config.eps);
        let mut chosen = Vec::new();
        let y = match &self.ffn {
            FeedForward::Dense(mlp) => mlp.forward(&x)?,
            FeedForward::Moe {
                experts, shared, ..
            } => {
                let routes = self.routes(&x, image, config).unwrap_or_default();
                chosen = routes
                    .iter()
                    .map(|r| {
                        let mut experts: Vec<usize> = r.iter().map(|(e, _)| *e).collect();
                        experts.sort();
                        experts
                    })
                    .collect();
                let mut y = shared.forward(&x)?;
                let mut tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts.len()];
                for (token, chosen) in routes.iter().enumerate() {
                    for (expert, weight) in chosen {
                        tokens[*expert].push((token, *weight));
                    }
                }
                let outputs: Vec<(usize, Matrix)> = tokens
                    .par_iter()
                    .enumerate()
                    .filter(|(_, tokens)| !tokens.is_empty())
                    .map(|(expert, tokens)| {
                        let mut rows = Matrix::new(tokens.len(), x.cols);
                        for (target, (token, _)) in rows.data.chunks_mut(x.cols).zip(tokens) {
                            target.copy_from_slice(x.row(*token));
                        }
                        experts[expert].forward(&rows).map(|out| (expert, out))
                    })
                    .collect::<Result<_, _>>()?;
                for (expert, out) in outputs {
                    for ((token, weight), row) in tokens[expert].iter().zip(out.data.chunks(out.cols)) {
                        let target = &mut y.data[token * y.cols..(token + 1) * y.cols];
                        for (t, r) in target.iter_mut().zip(row) {
                            *t += weight * r;
                        }
                    }
                }
                y
            }
        };
        hidden = add(&hidden, &y);
        Ok((hidden, chosen))
    }
}

fn add(a: &Matrix, b: &Matrix) -> Matrix {
    let mut sum = a.clone();
    sum.data.par_iter_mut().zip(&b.data).for_each(|(s, b)| *s += b);
    sum
}

/// Ling's "video rope": three position axes (time, height, width) spread
/// over the first 64 channels of a head as `[h w h w ... (24), t (8),
/// h w ... (24), t (8)]`, each channel `c` turning at frequency `c mod 32`
/// and paired with the channel 32 away (`rotate_half`).
pub struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    dim: usize,
}

impl Rope {
    /// Per-token `[t, h, w]` positions.
    pub fn new(positions: &[[f32; 3]], dim: usize, theta: f32) -> Self {
        let half = dim / 2;
        // Which axis each channel reads: sections [24, 8, 24, 8] of the
        // reference's `mrope_section = [8, 12, 12]`, height and width
        // alternating inside the spatial ones.
        let axis: Vec<usize> = (0..dim)
            .map(|c| match c % half {
                j if j < half * 3 / 4 => 1 + j % 2,
                _ => 0,
            })
            .collect();
        let mut cos = Vec::with_capacity(positions.len() * dim);
        let mut sin = Vec::with_capacity(positions.len() * dim);
        for position in positions {
            for c in 0..dim {
                let frequency = theta.powf(-2.0 * (c % half) as f32 / dim as f32);
                let angle = position[axis[c]] * frequency;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        Self { cos, sin, dim }
    }

    /// Turns the first `dim` channels of every head of `x` in place.
    fn apply(&self, x: &mut Matrix, head_dim: usize) {
        let (dim, half) = (self.dim, self.dim / 2);
        let cols = x.cols;
        x.data.par_chunks_mut(cols).enumerate().for_each(|(token, row)| {
            let cos = &self.cos[token * dim..(token + 1) * dim];
            let sin = &self.sin[token * dim..(token + 1) * dim];
            for head in row.chunks_mut(head_dim) {
                let original: Vec<f32> = head[..dim].to_vec();
                for c in 0..dim {
                    let rotated = match c < half {
                        true => -original[c + half],
                        false => original[c - half],
                    };
                    head[c] = original[c] * cos[c] + rotated * sin[c];
                }
            }
        });
    }
}

/// The whole language model minus its head.
pub struct BailingMoe {
    config: BailingConfig,
    /// int8, one scale per row: only the prompt's rows are ever read.
    embeddings: Quantized,
    layers: Vec<BailingLayer>,
    pub(crate) norm: Vec<f32>,
}

impl BailingMoe {
    /// Reads Ming's `mllm/` weights (`model.model.*`).
    pub fn read(
        file: &mut ShardedSafeTensors,
        config: BailingConfig,
        precision: Precision,
        experts: ExpertWeights,
    ) -> Result<Self, NetworkError> {
        let embeddings = Quantized::from_matrix(&file.matrix("model.model.word_embeddings.weight")?);
        let layers = (0..config.layers)
            .map(|i| BailingLayer::read(file, "model.model.layers", i, &config, precision, experts))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            norm: file.tensor("model.model.norm.weight")?.0,
            config,
            embeddings,
            layers,
        })
    }

    pub fn config(&self) -> &BailingConfig {
        &self.config
    }

    /// The 4-bit routed expert weight stored under `name` in the checkpoint
    /// (`model.model.layers.{i}.mlp.experts.{e}.{gate,up,down}_proj.weight`).
    pub(crate) fn expert_weight(&self, name: &str) -> Option<&Quantized> {
        let rest = name.strip_prefix("model.model.layers.")?;
        let mut parts = rest.split('.');
        let layer: usize = parts.next()?.parse().ok()?;
        let (Some("mlp"), Some("experts")) = (parts.next(), parts.next()) else {
            return None;
        };
        let expert: usize = parts.next()?.parse().ok()?;
        let FeedForward::Moe { experts, .. } = &self.layers.get(layer)?.ffn else {
            return None;
        };
        let mlp = experts.get(expert)?;
        let dense = match parts.next()? {
            "gate_proj" => &mlp.gate,
            "up_proj" => &mlp.up,
            "down_proj" => &mlp.down,
            _ => return None,
        };
        dense
            .quantized()
            .filter(|q| q.four_bit().is_some() && q.shape().1 % crate::quantized::BLOCK == 0)
    }

    /// The embedding rows of `ids`.
    pub fn embed(&self, ids: &[u32]) -> Result<Matrix, NetworkError> {
        let mut out = Matrix::new(ids.len(), self.config.hidden);
        for (target, id) in out.data.chunks_mut(self.config.hidden).zip(ids) {
            if *id as usize >= self.config.vocab_size {
                return Err(NetworkError::InvalidConfig(format!("token id {id} out of range")));
            }
            self.embeddings.dequantize_row(*id as usize, target);
        }
        Ok(out)
    }

    /// Every layer's input and, last, the final normed state: the
    /// `hidden_states` transformers returns, `layers + 1` of them.
    /// `image` marks the rows the image router scores.
    pub fn hidden_states(
        &self,
        embeds: Matrix,
        positions: &[[f32; 3]],
        image: &[bool],
    ) -> Result<Vec<Matrix>, NetworkError> {
        let rope = Rope::new(positions, self.config.rope_dim, self.config.rope_theta);
        let mut states = vec![embeds];
        for layer in &self.layers {
            let next = layer.forward(states.last().unwrap(), &rope, image, &self.config)?;
            states.push(next);
        }
        let last = states.pop().unwrap();
        states.push(rms_norm(&last, &self.norm, self.config.eps));
        Ok(states)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_rope_channels_follow_the_reference_layout() {
        // Channel c of 64 reads h, w alternately in 0..24 and 32..56, t in
        // 24..32 and 56..64; a token at (1, 0, 0) only turns the t channels.
        let rope = Rope::new(&[[1.0, 0.0, 0.0]], 64, 600_000.0);
        for c in 0..64 {
            let t = (24..32).contains(&c) || (56..64).contains(&c);
            assert_eq!(rope.sin[c] != 0.0, t, "channel {c}");
        }
        // Channel 0 (h) and 33 (w, frequency 1) at (0, 2, 3).
        let rope = Rope::new(&[[0.0, 2.0, 3.0]], 64, 600_000.0);
        assert!((rope.sin[0] - 2.0f32.sin()).abs() < 1e-6);
        assert!((rope.sin[33] - (3.0 * 600_000f32.powf(-2.0 / 64.0)).sin()).abs() < 1e-6);
    }

    #[test]
    fn router_keeps_the_best_groups_and_normalises() {
        let config = BailingConfig {
            vocab_size: 1,
            hidden: 1,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            head_dim: 128,
            rope_dim: 64,
            rope_theta: 1.0,
            eps: 1e-6,
            dense_layers: 0,
            experts: 8,
            top_k: 2,
            groups: 4,
            top_groups: 1,
            routed_scale: 2.0,
        };
        // Logits per expert through a 1-wide input of 1.
        let logits = [0.0, 0.0, 3.0, -3.0, 1.0, 1.0, 0.0, 0.0];
        let router = Router {
            weight: Matrix::from_vec(8, 1, logits.to_vec()),
            bias: vec![0.0; 8],
        };
        let chosen = router.route(&Matrix::from_vec(1, 1, vec![1.0]), &config);
        // Group 2 ({4, 5}, 2 x sigmoid(1)) beats group 1 ({2, 3}).
        let mut experts: Vec<usize> = chosen[0].iter().map(|(e, _)| *e).collect();
        experts.sort();
        assert_eq!(experts, vec![4, 5]);
        let total: f32 = chosen[0].iter().map(|(_, w)| w).sum();
        assert!((total - 2.0).abs() < 1e-6);
    }
}
