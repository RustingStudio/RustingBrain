//! The training step of a [`TransformerLm`] as XLA programs, with the
//! weights, optimizer moments and accumulated gradients kept on the device.
//!
//! Covers the dense decoder: tied embeddings, attention blocks with RoPE,
//! SwiGLU, looped blocks, cross-entropy with z-loss, global-norm clipping,
//! AdamW and Muon. The math follows the host path operation for operation, so
//! a checkpoint moves between the two; [`TransformerLm::to_xla`] is the way
//! in. It also trains the [`crate::LmFeatures`], which the host does not run yet.
//!
//! Everything runs in FP32 on the first device of the plugin.
// ponytail: one device, FP32. BF16 through `Graph::convert` and the other
// TPU cores as replicas come once this path is measured on a TPU.

use super::hlo::{DType, Graph, V};
use super::pjrt::{Buffer, Client, Executable, Result, XlaError};
use crate::batch::TokenBatch;
use crate::matrix::Matrix;
use crate::mixer::MixerKind;
use crate::muon::NS_COEFFICIENTS;
use crate::network::NetworkError;
use crate::optimizers::Optimizer;
use crate::transformer::{TransformerConfig, TransformerLm, ngram_bucket};
use std::collections::HashMap;

const F32: DType = DType::F32;
const I32: DType = DType::I32;

/// `x * W^T` for `x` of `[rows, in]` and a weight of `[out, in]`.
fn linear(g: &mut Graph, x: V, weight: V) -> V {
    let transposed = g.swap(weight);
    g.matmul(x, transposed)
}

fn rms_norm(g: &mut Graph, x: V, gain: V, eps: f32) -> V {
    let width = *g.shape(x).last().unwrap();
    let squares = g.mul(x, x);
    let mean = g.sum_last(squares);
    let mean = g.scale(mean, 1.0 / width as f64);
    let eps = g.splat(eps as f64, F32, &[]);
    let shifted = g.add(mean, eps);
    let inverse = g.rsqrt(shifted);
    let normalized = g.mul(x, inverse);
    g.mul(normalized, gain)
}

// ponytail: the backward pass keeps both the exponentials and the result; a
// softmax operation with its own gradient halves that if a device runs short.
fn softmax(g: &mut Graph, x: V) -> V {
    let shift = g.max_last(x);
    let centered = g.sub(x, shift);
    let weights = g.exp(centered);
    let sum = g.sum_last(weights);
    g.div(weights, sum)
}

/// Constants of the attention: RoPE tables and the causal mask.
struct Tables {
    /// `[t, 1, head_dim / 2]`
    cos: V,
    /// `[t, 2, head_dim / 2]`, negated for the first half of a head.
    sin: V,
    /// `[t, t]`: whether a row may read a column.
    mask: V,
}

fn tables(g: &mut Graph, c: &TransformerConfig, t: usize) -> Tables {
    let shape = [t, 1, c.head_dim / 2];
    // frequency = base^(-2 channel / head_dim)
    let channel = g.iota(2, F32, &shape);
    let exponent = g.scale(
        channel,
        -2.0 * (c.rope_base as f64).ln() / c.head_dim as f64,
    );
    let frequency = g.exp(exponent);
    let position = g.iota(0, F32, &shape);
    let angle = g.mul(position, frequency);
    let (cos, sin) = (g.cos(angle), g.sin(angle));
    // -1 for the first half of a head, +1 for the second.
    let half = g.iota(0, F32, &[2, 1]);
    let sign = g.scale(half, 2.0);
    let one = g.splat(1.0, F32, &[]);
    let sign = g.sub(sign, one);
    let sin = g.mul(sin, sign);
    let row = g.iota(0, I32, &[t, t]);
    let column = g.iota(1, I32, &[t, t]);
    Tables {
        cos,
        sin,
        mask: g.compare("GE", row, column),
    }
}

/// One layer's parameters from [`TransformerConfig::extra_shapes`].
#[derive(Clone, Copy, Default)]
struct LayerExtras {
    query_gain: Option<V>,
    key_gain: Option<V>,
    gate: Option<V>,
    value_mix: Option<V>,
}

/// `x` is `[b * t, d_model]`; `weights` are query, key, value and output.
/// `first_values` holds the first layer's values for the value residual: the
/// first layer fills it, later ones mix it in.
#[allow(clippy::too_many_arguments)]
fn attention(
    g: &mut Graph,
    c: &TransformerConfig,
    x: V,
    weights: &[V],
    extras: LayerExtras,
    first_values: &mut Option<V>,
    b: usize,
    t: usize,
    tables: &Tables,
) -> V {
    let (heads, width) = (c.n_heads, c.head_dim);
    let split = |g: &mut Graph, weight: V, gain: Option<V>| {
        let y = linear(g, x, weight);
        let y = g.reshape(y, &[b, t, heads, width]);
        let y = g.transpose(y, &[0, 2, 1, 3]);
        match gain {
            Some(gain) => rms_norm(g, y, gain, c.rmsnorm_eps),
            None => y,
        }
    };
    let rotate = |g: &mut Graph, y: V| {
        // Channel j pairs with channel j + width / 2:
        // (lo, hi) -> (lo cos - hi sin, hi cos + lo sin).
        let pairs = g.reshape(y, &[b, heads, t, 2, width / 2]);
        let swapped = g.reverse(pairs, 3);
        let direct = g.mul(pairs, tables.cos);
        let crossed = g.mul(swapped, tables.sin);
        let rotated = g.add(direct, crossed);
        g.reshape(rotated, &[b, heads, t, width])
    };
    let query = split(g, weights[0], extras.query_gain);
    let query = rotate(g, query);
    let key = split(g, weights[1], extras.key_gain);
    let key = rotate(g, key);
    let mut value = split(g, weights[2], None);
    match (*first_values, extras.value_mix) {
        (None, _) => *first_values = Some(value),
        (Some(first), Some(mix)) => {
            // mix * value + (1 - mix) * first = first + mix * (value - first)
            let difference = g.sub(value, first);
            let mixed = g.mul(difference, mix);
            value = g.add(first, mixed);
        }
        (Some(_), None) => {}
    }
    let key = g.swap(key);
    let scores = g.matmul(query, key);
    let scores = g.scale(scores, 1.0 / (width as f64).sqrt());
    // exp(-1e30 - max) is an exact zero, as the host's mask gives.
    let hidden = g.splat(-1e30, F32, &[]);
    let scores = g.select(tables.mask, scores, hidden);
    let weights_over_time = softmax(g, scores);
    let mixed = g.matmul(weights_over_time, value);
    let merged = g.transpose(mixed, &[0, 2, 1, 3]);
    let merged = match extras.gate {
        Some(gate) => {
            let open = linear(g, x, gate);
            let open = g.logistic(open);
            let per_head = g.shape(open)[1] == heads;
            let open = g.reshape(open, &[b, t, heads, if per_head { 1 } else { width }]);
            g.mul(merged, open)
        }
        None => merged,
    };
    let merged = g.reshape(merged, &[b * t, heads * width]);
    linear(g, merged, weights[3])
}

/// `cap * tanh(x / cap)`, with tanh(y) = 2 logistic(2 y) - 1.
fn soft_cap(g: &mut Graph, x: V, cap: f32) -> V {
    let cap = cap as f64;
    let y = g.scale(x, 2.0 / cap);
    let y = g.logistic(y);
    let y = g.scale(y, 2.0 * cap);
    let shift = g.splat(cap, F32, &[]);
    g.sub(y, shift)
}

/// Cross-entropy and z-loss, each a mean over the positions of weight 1.
/// `tokens` and `targets` are `[b, t]` ids, `weights` is `[b, t]`, and
/// `ngrams` holds a `[b, t]` table row per n-gram order.
fn losses(
    g: &mut Graph,
    c: &TransformerConfig,
    p: &[V],
    [tokens, targets, weights]: [V; 3],
    ngrams: &[V],
    z_weight: f32,
) -> (V, V) {
    let (b, t) = (g.shape(tokens)[0], g.shape(tokens)[1]);
    let rows = b * t;
    let tables = tables(g, c, t);
    let base = 2 + 9 * c.n_layers;
    let (blocks, final_norm) = (&p[1..base - 1], p[base - 1]);
    let f = &c.features;
    let mut extras = p[base..].iter().copied();
    let layers: Vec<LayerExtras> = (0..c.n_layers)
        .map(|layer| {
            let mut e = LayerExtras::default();
            if f.qk_norm {
                (e.query_gain, e.key_gain) = (extras.next(), extras.next());
            }
            if f.attention_gate.is_some() {
                e.gate = extras.next();
            }
            if f.value_residual && layer > 0 {
                e.value_mix = extras.next();
            }
            e
        })
        .collect();
    let ids = g.reshape(tokens, &[rows]);
    let mut hidden = g.take(p[0], ids);
    for (&rows_of_table, table) in ngrams.iter().zip(extras) {
        let ids = g.reshape(rows_of_table, &[rows]);
        let looked_up = g.take(table, ids);
        hidden = g.add(hidden, looked_up);
    }
    let mut first_values = None;
    for index in c.schedule() {
        let block = &blocks[9 * index..9 * index + 9];
        let normalized = rms_norm(g, hidden, block[0], c.rmsnorm_eps);
        let attended = attention(
            g,
            c,
            normalized,
            &block[1..5],
            layers[index],
            &mut first_values,
            b,
            t,
            &tables,
        );
        hidden = g.add(hidden, attended);
        let normalized = rms_norm(g, hidden, block[5], c.rmsnorm_eps);
        let gate = linear(g, normalized, block[6]);
        let open = g.logistic(gate);
        let gate = g.mul(gate, open);
        let up = linear(g, normalized, block[7]);
        let gated = g.mul(gate, up);
        let fed = linear(g, gated, block[8]);
        hidden = g.add(hidden, fed);
    }
    let hidden = rms_norm(g, hidden, final_norm, c.rmsnorm_eps);
    let mut logits = linear(g, hidden, p[0]);
    if let Some(cap) = f.logit_softcap {
        logits = soft_cap(g, logits, cap);
    }
    let shift = g.max_last(logits);
    let centered = g.sub(logits, shift);
    let exponentials = g.exp(centered);
    let sum = g.sum_last(exponentials);
    let log_sum = g.log(sum);
    let log_sum = g.add(log_sum, shift);
    // The target's logit is its embedding row times the hidden state, which
    // needs no `[rows, vocab]` one-hot.
    let targets = g.reshape(targets, &[rows]);
    let target_rows = g.take(p[0], targets);
    let products = g.mul(hidden, target_rows);
    let mut target_logit = g.sum_last(products);
    if let Some(cap) = f.logit_softcap {
        target_logit = soft_cap(g, target_logit, cap);
    }
    let weights = g.reshape(weights, &[rows, 1]);
    let count = g.total(weights);
    let surprise = g.sub(log_sum, target_logit);
    let surprise = g.mul(surprise, weights);
    let surprise = g.total(surprise);
    let squares = g.mul(log_sum, log_sum);
    let squares = g.mul(squares, weights);
    let squares = g.total(squares);
    let squares = g.scale(squares, z_weight as f64);
    (g.div(surprise, count), g.div(squares, count))
}

/// `(weights.., [accumulated..,] tokens, targets, position weights, n-gram
/// rows..)` to the cross-entropy alone, or with `train` to `(accumulated +
/// gradients.., cross-entropy, z-loss)`.
fn loss_program(
    c: &TransformerConfig,
    shapes: &[[usize; 2]],
    b: usize,
    t: usize,
    z_weight: f32,
    train: bool,
) -> String {
    let mut g = Graph::new();
    let p: Vec<V> = shapes.iter().map(|s| g.input(F32, s)).collect();
    let accumulated: Vec<V> = shapes
        .iter()
        .filter(|_| train)
        .map(|s| g.input(F32, s))
        .collect();
    let batch = [
        g.input(I32, &[b, t]),
        g.input(I32, &[b, t]),
        g.input(F32, &[b, t]),
    ];
    let orders = c.features.ngram.as_ref().map_or(0, |n| n.orders.len());
    let ngrams: Vec<V> = (0..orders).map(|_| g.input(I32, &[b, t])).collect();
    let (cross_entropy, z_loss) = losses(&mut g, c, &p, batch, &ngrams, z_weight);
    if !train {
        return g.emit(&[cross_entropy]);
    }
    let objective = g.add(cross_entropy, z_loss);
    let gradients = g.grad(objective, &p);
    let mut outputs: Vec<V> = accumulated
        .iter()
        .zip(gradients)
        .map(|(&sum, gradient)| g.add(sum, gradient))
        .collect();
    outputs.extend([cross_entropy, z_loss]);
    g.emit(&outputs)
}

/// `(weights.., accumulated.., first moments.., second moments of the Adam
/// parameters.., learning rate, scale, norm limit, 1 - beta1^step,
/// 1 - beta2^step)` to `(weights.., first moments.., second moments.., norm)`.
/// Follows `optimizers::step_clipped` and `Param::step`; the rates in `rules`
/// are not read.
fn apply_program(shapes: &[[usize; 2]], rules: &[Optimizer]) -> String {
    let mut g = Graph::new();
    let inputs = |g: &mut Graph, wanted: &dyn Fn(&Optimizer) -> bool| -> Vec<V> {
        shapes
            .iter()
            .zip(rules)
            .filter(|(_, rule)| wanted(rule))
            .map(|(s, _)| g.input(F32, s))
            .collect()
    };
    let weights = inputs(&mut g, &|_| true);
    let accumulated = inputs(&mut g, &|_| true);
    let first = inputs(&mut g, &|_| true);
    let mut second = inputs(&mut g, &|rule| matches!(rule, Optimizer::Adam { .. })).into_iter();
    let [rate, scale, limit, correction1, correction2] = [(); 5].map(|()| g.input(F32, &[]));
    let constant = |g: &mut Graph, value: f64| g.splat(value, F32, &[]);

    let mut squares = constant(&mut g, 0.0);
    for &sum in &accumulated {
        let square = g.mul(sum, sum);
        let square = g.total(square);
        squares = g.add(squares, square);
    }
    let norm = g.sqrt(squares);
    // False for an infinite norm and for NaN: the step is then skipped.
    let largest = constant(&mut g, 3.0e38);
    let finite = g.compare("LT", norm, largest);
    let over = g.compare("GT", norm, limit);
    let ratio = g.div(limit, norm);
    let one = constant(&mut g, 1.0);
    let clip = g.select(over, ratio, one);
    let factor = g.mul(scale, clip);

    let (mut new_weights, mut new_first, mut new_second) = (vec![], vec![], vec![]);
    for (i, rule) in rules.iter().enumerate() {
        let (weight, moment) = (weights[i], first[i]);
        let gradient = g.mul(accumulated[i], factor);
        match *rule {
            Optimizer::Adam {
                beta1,
                beta2,
                epsilon,
                weight_decay,
                ..
            } => {
                let variance = second.next().unwrap();
                let kept = g.scale(moment, beta1 as f64);
                let added = g.scale(gradient, 1.0 - beta1 as f64);
                let mean = g.add(kept, added);
                let kept = g.scale(variance, beta2 as f64);
                let square = g.mul(gradient, gradient);
                let added = g.scale(square, 1.0 - beta2 as f64);
                let spread = g.add(kept, added);
                let mean_hat = g.div(mean, correction1);
                let spread_hat = g.div(spread, correction2);
                let root = g.sqrt(spread_hat);
                let epsilon = constant(&mut g, epsilon as f64);
                let root = g.add(root, epsilon);
                let update = g.div(mean_hat, root);
                let decay = g.scale(weight, weight_decay as f64);
                let update = g.add(update, decay);
                let update = g.mul(update, rate);
                new_weights.push((g.sub(weight, update), weight));
                new_first.push((mean, moment));
                new_second.push((spread, variance));
            }
            Optimizer::Muon {
                momentum,
                nesterov,
                ns_steps,
                weight_decay,
                ..
            } => {
                let [rows, cols] = shapes[i];
                let kept = g.scale(moment, momentum as f64);
                let buffer = g.add(kept, gradient);
                let update = match nesterov {
                    true => {
                        let ahead = g.scale(buffer, momentum as f64);
                        g.add(gradient, ahead)
                    }
                    false => buffer,
                };
                // Newton-Schulz on the wide orientation, as `muon::newton_schulz`.
                let tall = rows > cols;
                let mut x = if tall { g.swap(update) } else { update };
                let square = g.mul(x, x);
                let square = g.total(square);
                let length = g.sqrt(square);
                let tiny = constant(&mut g, 1e-7);
                let length = g.add(length, tiny);
                x = g.div(x, length);
                let (a, b, c) = NS_COEFFICIENTS;
                for _ in 0..ns_steps {
                    let transposed = g.swap(x);
                    let gram = g.matmul(x, transposed);
                    let gram2 = g.matmul(gram, gram);
                    let linear_part = g.scale(gram, b as f64);
                    let square_part = g.scale(gram2, c as f64);
                    let polynomial = g.add(linear_part, square_part);
                    let product = g.matmul(polynomial, x);
                    let kept = g.scale(x, a as f64);
                    x = g.add(product, kept);
                }
                if tall {
                    x = g.swap(x);
                }
                let update = g.scale(x, 0.2 * (rows.max(cols) as f64).sqrt());
                let decay = g.scale(weight, weight_decay as f64);
                let update = g.add(update, decay);
                let update = g.mul(update, rate);
                new_weights.push((g.sub(weight, update), weight));
                new_first.push((buffer, moment));
            }
            _ => unreachable!("XlaLm::new admits Adam and Muon only"),
        }
    }
    let mut outputs: Vec<V> = [new_weights, new_first, new_second]
        .concat()
        .into_iter()
        .map(|(new, old)| g.select(finite, new, old))
        .collect();
    outputs.push(norm);
    g.emit(&outputs)
}

/// A [`TransformerLm`] resident on an XLA device.
pub struct XlaLm {
    client: Client,
    config: TransformerConfig,
    z_loss: f32,
    shapes: Vec<[usize; 2]>,
    /// Which parameters carry a second moment.
    adam: Vec<bool>,
    apply: Executable,
    /// By batch size, sequence length and whether it is the training program:
    /// an XLA program has fixed shapes.
    programs: HashMap<(usize, usize, bool), Executable>,
    weights: Vec<Buffer>,
    first: Vec<Buffer>,
    second: Vec<Buffer>,
    zeros: Vec<Buffer>,
    accumulated: Option<Vec<Buffer>>,
}

impl std::fmt::Debug for XlaLm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("XlaLm")
    }
}

fn scalar(buffer: &Buffer) -> Result<f32> {
    Ok(buffer.to_vec::<f32>()?[0])
}

impl XlaLm {
    /// Loads the plugin, uploads the weights and moments of `model` and
    /// compiles its optimizer step. The optimizer's settings other than the
    /// learning rate are fixed from here on.
    pub fn new(plugin: &str, model: &mut TransformerLm) -> Result<Self> {
        let c = model.config.clone();
        let unsupported = [
            (!c.tie_embeddings, "untied embeddings"),
            (!c.causal, "a bidirectional model"),
            (c.n_kv_heads != c.n_heads, "grouped-query attention"),
            (!c.moe_layers.is_empty(), "mixture-of-experts layers"),
            (
                c.mixers.iter().any(|kind| *kind != MixerKind::Attention),
                "a mixer other than attention",
            ),
            (c.mtp.is_some(), "an MTP head"),
            (c.lora.is_some(), "LoRA"),
            (c.rope_scaling.is_some(), "RoPE scaling"),
        ];
        if let Some((_, what)) = unsupported.iter().find(|(present, _)| *present) {
            return Err(XlaError(format!(
                "the XLA backend does not cover {what} yet"
            )));
        }
        let mut expected = vec![[c.vocab_size, c.d_model]];
        let inner = c.n_heads * c.head_dim;
        for _ in 0..c.n_layers {
            expected.extend([
                [1, c.d_model],
                [inner, c.d_model],
                [inner, c.d_model],
                [inner, c.d_model],
            ]);
            expected.extend([[c.d_model, inner], [1, c.d_model]]);
            expected.extend([
                [c.d_ff, c.d_model],
                [c.d_ff, c.d_model],
                [c.d_model, c.d_ff],
            ]);
        }
        expected.push([1, c.d_model]);
        expected.extend(c.extra_shapes());

        let client = Client::load(plugin)?;
        let optimizer = model.optimizer.clone();
        let z_loss = model.z_loss;
        let (mut shapes, mut rules) = (vec![], vec![]);
        let (mut weights, mut first, mut second, mut zeros) = (vec![], vec![], vec![], vec![]);
        for param in model.params_mut() {
            let shape = [param.value.rows, param.value.cols];
            let rule = if param.hidden_matrix {
                optimizer.clone()
            } else {
                optimizer.adam_half()
            };
            let rule = if shape[0] == 1 {
                rule.without_weight_decay()
            } else {
                rule
            };
            let (moment1, moment2) = param.host_moments();
            weights.push(client.buffer(&param.value.data, &shape, 0)?);
            first.push(client.buffer(&moment1.data, &shape, 0)?);
            match rule {
                Optimizer::Adam { .. } => second.push(client.buffer(&moment2.data, &shape, 0)?),
                Optimizer::Muon { .. } => {}
                _ => {
                    return Err(XlaError(
                        "the XLA backend steps with Adam or Muon only".into(),
                    ));
                }
            }
            zeros.push(client.buffer(&vec![0.0f32; shape[0] * shape[1]], &shape, 0)?);
            shapes.push(shape);
            rules.push(rule);
        }
        if shapes != expected {
            return Err(XlaError(
                "the model's parameters are not laid out as the XLA backend expects".into(),
            ));
        }
        let apply = client.compile(&apply_program(&shapes, &rules))?;
        let adam = rules
            .iter()
            .map(|rule| matches!(rule, Optimizer::Adam { .. }))
            .collect();
        Ok(Self {
            client,
            config: c,
            z_loss,
            shapes,
            adam,
            apply,
            programs: HashMap::new(),
            weights,
            first,
            second,
            zeros,
            accumulated: None,
        })
    }

    pub fn platform(&self) -> Result<String> {
        self.client.platform()
    }

    fn run(&mut self, batch: &TokenBatch, train: bool) -> Result<Vec<Buffer>> {
        if batch.is_padded() {
            return Err(XlaError(
                "the XLA backend takes sequences of one length".into(),
            ));
        }
        let (b, t, rows) = (batch.batch(), batch.seq_len(), batch.rows());
        let tokens: Vec<i32> = batch.ids().iter().map(|&id| id as i32).collect();
        let (mut targets, mut weights) = (vec![0i32; rows], vec![0.0f32; rows]);
        for row in (0..rows).filter(|&row| batch.predicts(row)) {
            targets[row] = tokens[row + 1];
            weights[row] = 1.0;
        }
        let key = (b, t, train);
        if !self.programs.contains_key(&key) {
            let text = loss_program(&self.config, &self.shapes, b, t, self.z_loss, train);
            self.programs.insert(key, self.client.compile(&text)?);
        }
        let dims = [b, t];
        let mut inputs = vec![
            self.client.buffer(&tokens, &dims, 0)?,
            self.client.buffer(&targets, &dims, 0)?,
            self.client.buffer(&weights, &dims, 0)?,
        ];
        for &order in self.config.features.ngram.iter().flat_map(|n| &n.orders) {
            let buckets = self.config.features.ngram.as_ref().unwrap().buckets;
            let rows: Vec<i32> = batch
                .ids()
                .chunks(t)
                .flat_map(|sequence| {
                    (0..t).map(move |end| ngram_bucket(sequence, end, order, buckets) as i32)
                })
                .collect();
            inputs.push(self.client.buffer(&rows, &dims, 0)?);
        }
        let mut arguments: Vec<&Buffer> = self.weights.iter().collect();
        if train {
            arguments.extend(self.accumulated.as_ref().unwrap_or(&self.zeros));
        }
        arguments.extend(&inputs);
        self.programs[&key].run(&arguments)
    }

    /// Adds the gradient of the batch to the accumulated one; returns the
    /// cross-entropy and the z-loss.
    pub fn accumulate(&mut self, batch: &TokenBatch) -> Result<(f32, f32)> {
        let mut outputs = self.run(batch, true)?;
        let count = self.shapes.len();
        let losses = (scalar(&outputs[count])?, scalar(&outputs[count + 1])?);
        outputs.truncate(count);
        self.accumulated = Some(outputs);
        Ok(losses)
    }

    /// The cross-entropy of the batch.
    pub fn evaluate(&mut self, batch: &TokenBatch) -> Result<f32> {
        scalar(&self.run(batch, false)?[0])
    }

    pub fn zero_grad(&mut self) {
        self.accumulated = None;
    }

    /// One optimizer step from the accumulated gradient times `scale`,
    /// clipped to `max_norm`, as `optimizers::step_clipped`. Returns the norm
    /// before the clip; when it is not finite, nothing has changed.
    pub fn step(
        &mut self,
        optimizer: &Optimizer,
        step: usize,
        scale: f32,
        max_norm: f32,
    ) -> Result<f32> {
        let Some(accumulated) = self.accumulated.take() else {
            return Err(XlaError(
                "an optimizer step needs an accumulated gradient".into(),
            ));
        };
        let Optimizer::Adam {
            learning_rate,
            beta1,
            beta2,
            ..
        } = optimizer.adam_half()
        else {
            return Err(XlaError(
                "the XLA backend steps with Adam or Muon only".into(),
            ));
        };
        let corrections = [1.0 - beta1.powi(step as i32), 1.0 - beta2.powi(step as i32)];
        let scalars = [
            learning_rate,
            scale,
            max_norm,
            corrections[0],
            corrections[1],
        ]
        .iter()
        .map(|value| self.client.buffer(&[*value], &[], 0))
        .collect::<Result<Vec<_>>>()?;
        let lists = [
            &self.weights,
            &accumulated,
            &self.first,
            &self.second,
            &scalars,
        ];
        let arguments: Vec<&Buffer> = lists.into_iter().flatten().collect();
        let mut outputs = self.apply.run(&arguments)?;
        let norm = scalar(&outputs.pop().unwrap())?;
        let count = self.shapes.len();
        self.second = outputs.split_off(2 * count);
        self.first = outputs.split_off(count);
        self.weights = outputs;
        Ok(norm)
    }

    /// Copies the weights and moments back into `model`'s host parameters.
    pub fn download(&self, model: &mut TransformerLm) -> std::result::Result<(), NetworkError> {
        let mut second = self.second.iter();
        for (i, param) in model.params_mut().into_iter().enumerate() {
            let [rows, cols] = self.shapes[i];
            let matrix =
                |buffer: &Buffer| Ok::<_, XlaError>(Matrix::from_vec(rows, cols, buffer.to_vec()?));
            let moment2 = match self.adam[i] {
                true => matrix(second.next().unwrap())?,
                false => param.host_moments().1.clone(),
            };
            param.set_value(matrix(&self.weights[i])?)?;
            param.set_moments(matrix(&self.first[i])?, moment2)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three clipped Muon steps, two batches each, on the host and through
    /// XLA from the same weights: losses, gradient norms and the final
    /// weights and moments agree. Runs with `PJRT_PLUGIN` set.
    #[test]
    fn training_matches_the_host() {
        let Ok(plugin) = std::env::var("PJRT_PLUGIN") else {
            eprintln!("PJRT_PLUGIN is not set: test skipped");
            return;
        };
        let build = || {
            TransformerLm::builder()
                .vocab_size(50)
                .d_model(16)
                .n_layers(2)
                .heads(2, 2, 8)
                .d_ff(40)
                .moe_layers(0..0)
                .max_seq_len(8)
                .optimizer(Optimizer::muon(0.02, 0.1))
                .seed(7)
                .z_loss(1e-2)
                .build()
                .unwrap()
        };
        let (mut host, mut device) = (build(), build());
        device.to_xla(&plugin).unwrap();
        let batch = |offset: u32| {
            let rows: Vec<Vec<u32>> = (0..3)
                .map(|r| (0..8).map(|i| (offset + 7 * r + i * i) % 50).collect())
                .collect();
            TokenBatch::new(&rows).unwrap()
        };
        let close = |a: f32, b: f32, what: &str| {
            assert!(
                (a - b).abs() <= 2e-4 + 2e-3 * a.abs(),
                "{what}: host {a}, XLA {b}"
            )
        };
        for step in 0..3 {
            let mut results = vec![];
            for model in [&mut host, &mut device] {
                model.zero_grad();
                let mut seen = vec![];
                for part in 0..2 {
                    let loss = model.accumulate_step(&batch(step * 11 + part * 5)).unwrap();
                    seen.extend([loss.lm_loss, loss.auxiliary_loss]);
                }
                // A limit under the norm, so the clip takes part.
                seen.push(model.step_clipped(0.5, 0.3).unwrap());
                seen.push(model.evaluate(&batch(40)).unwrap().lm_loss);
                results.push(seen);
            }
            for (a, b) in results[0].iter().zip(&results[1]) {
                close(*a, *b, &format!("step {step}"));
            }
        }
        device.sync_from_device().unwrap();
        for (i, (a, b)) in host
            .params_mut()
            .into_iter()
            .zip(device.params_mut())
            .enumerate()
        {
            let (a1, a2) = a.host_moments();
            let (b1, b2) = b.host_moments();
            for (x, y) in [(&a.value, &b.value), (a1, b1), (a2, b2)] {
                for (x, y) in x.data.iter().zip(&y.data) {
                    close(*x, *y, &format!("parameter {i}"));
                }
            }
        }
    }

    /// Every [`crate::LmFeatures`] on, with a looped block: the gradient of
    /// each extra parameter, of the embedding and of a query weight agrees
    /// with central differences of the loss. Runs with `PJRT_PLUGIN` set.
    #[test]
    fn feature_gradients_match_finite_differences() {
        use crate::{AttentionGate, LmFeatures, LoopConfig, NgramConfig};
        let Ok(plugin) = std::env::var("PJRT_PLUGIN") else {
            eprintln!("PJRT_PLUGIN is not set: test skipped");
            return;
        };
        let rows: Vec<Vec<u32>> = (0..2)
            .map(|r| (0..8).map(|i| (3 + 7 * r + i * i) % 50).collect())
            .collect();
        let batch = TokenBatch::new(&rows).unwrap();
        for gate in [AttentionGate::Head, AttentionGate::Element] {
            let mut model = TransformerLm::builder()
                .vocab_size(50)
                .d_model(16)
                .n_layers(2)
                .heads(2, 2, 8)
                .d_ff(40)
                .moe_layers(0..0)
                .max_seq_len(8)
                .optimizer(Optimizer::muon(0.02, 0.1))
                .seed(7)
                .z_loss(0.0)
                .looping(LoopConfig {
                    start: 1,
                    len: 1,
                    count: 2,
                })
                .features(LmFeatures {
                    qk_norm: true,
                    attention_gate: Some(gate),
                    value_residual: true,
                    logit_softcap: Some(3.0),
                    ngram: Some(NgramConfig {
                        orders: vec![2, 3],
                        buckets: 7,
                    }),
                })
                .build()
                .unwrap();
            let base = 2 + 9 * model.config.n_layers;
            // Away from the initial ones and zeros, so every path carries a gradient.
            for (i, extra) in model.extras.iter_mut().enumerate() {
                for (j, value) in extra.value.data.iter_mut().enumerate() {
                    *value += 0.3 * ((i * 31 + j) as f32).sin();
                }
            }
            let mut lm = XlaLm::new(&plugin, &mut model).unwrap();
            lm.accumulate(&batch).unwrap();
            let gradients: Vec<Vec<f32>> = lm
                .accumulated
                .as_ref()
                .unwrap()
                .iter()
                .map(|buffer| buffer.to_vec().unwrap())
                .collect();
            let mut checked = vec![0, 2];
            checked.extend(base..lm.shapes.len());
            for i in checked {
                let original: Vec<f32> = lm.weights[i].to_vec().unwrap();
                for j in [0, original.len() - 1] {
                    let mut loss_at = |delta: f32| {
                        let mut moved = original.clone();
                        moved[j] += delta;
                        lm.weights[i] = lm.client.buffer(&moved, &lm.shapes[i], 0).unwrap();
                        lm.evaluate(&batch).unwrap()
                    };
                    let eps = 1e-2;
                    let numeric = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
                    let analytic = gradients[i][j];
                    assert!(
                        (numeric - analytic).abs() <= 3e-4 + 0.05 * analytic.abs(),
                        "{gate:?} parameter {i} entry {j}: numeric {numeric}, analytic {analytic}"
                    );
                }
                lm.weights[i] = lm.client.buffer(&original, &lm.shapes[i], 0).unwrap();
            }
        }
    }
}
