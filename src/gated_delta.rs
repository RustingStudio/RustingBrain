//! Gated DeltaNet: a linear-attention mixer with a decaying, delta-rule
//! updated state per head.
//!
//! Per head, with `S_0 = 0` (`d_v x d_k`):
//!
//! ```text
//! S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
//! o_t = S_t q_t
//! ```
//!
//! `q`, `k`, `v` come from projections through a short causal depthwise
//! convolution and SiLU, `q` and `k` are L2-normed per head, `beta` and
//! `alpha` are one scalar per head and token. The output is RMS-normed per
//! head, gated by a low-rank sigmoid gate, and projected back to `d_model`.
//! `rustingbrainupdate.md`, Phase 3, holds the normative definition.

// Index loops read as the formulas they implement.
#![allow(clippy::needless_range_loop)]

use crate::batch::Layout;
use crate::ffn::{silu, silu_derivative};
use crate::gated_delta_math::{depthwise_causal_conv, l2_normalize_heads};
use crate::matrix::Matrix;
use crate::network::NetworkError;
use crate::norm::RmsNorm;
use crate::param::{Linear, Param};
use rand::Rng;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

/// Shape of one Gated DeltaNet layer. The default is the Kaze-T-v0.2 layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GatedDeltaConfig {
    pub n_heads: usize,
    /// Key (and query) width per head.
    pub key_dim: usize,
    /// Value width per head.
    pub value_dim: usize,
    /// Causal convolution taps; 0 disables the convolution and its SiLU.
    pub conv_size: usize,
    /// Rank of the output gate `W_g2 W_g1`.
    pub gate_rank: usize,
    /// Rows per chunk in the chunked (training) form.
    pub chunk: usize,
}

impl GatedDeltaConfig {
    /// Weights in one layer of this shape on a `d_model` residual stream.
    pub fn num_parameters(&self, d_model: usize) -> usize {
        usize::try_from(self.weights(d_model as u128)).unwrap_or(usize::MAX)
    }

    /// [`Self::num_parameters`] in saturating `u128`, so `load_bin` can size a
    /// crafted header without overflowing.
    pub(crate) fn weights(&self, d_model: u128) -> u128 {
        let [heads, key, value, conv, rank] = [
            self.n_heads,
            self.key_dim,
            self.value_dim,
            self.conv_size,
            self.gate_rank,
        ]
        .map(|v| v as u128);
        let keys = heads.saturating_mul(key);
        let values = heads.saturating_mul(value);
        let projected = keys.saturating_mul(2).saturating_add(values);
        [
            d_model.saturating_mul(projected),
            values.saturating_mul(d_model),
            d_model.saturating_mul(heads).saturating_mul(2),
            heads.saturating_mul(2),
            projected.saturating_mul(conv),
            rank.saturating_mul(d_model.saturating_add(values)),
            value,
        ]
        .into_iter()
        .fold(0, u128::saturating_add)
    }

    pub(crate) fn validate(&self) -> Result<(), NetworkError> {
        if [
            self.n_heads,
            self.key_dim,
            self.value_dim,
            self.gate_rank,
            self.chunk,
        ]
        .contains(&0)
        {
            return Err(NetworkError::InvalidConfig(format!(
                "gated_delta needs non-zero heads, widths, gate rank and chunk: {self:?}"
            )));
        }
        Ok(())
    }
}

impl Default for GatedDeltaConfig {
    fn default() -> Self {
        Self {
            n_heads: 8,
            key_dim: 96,
            value_dim: 256,
            conv_size: 4,
            gate_rank: 16,
            chunk: 64,
        }
    }
}

const NORM_EPS: f32 = 1e-6;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GatedDeltaNet {
    pub config: GatedDeltaConfig,
    /// `W_q`, `W_k`, `W_v`.
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    /// `W_a`: one decay logit per head.
    pub decay: Linear,
    /// `b_a`, `[1, n_heads]`.
    pub decay_bias: Param,
    /// `lambda`, `[1, n_heads]`: `log alpha = -exp(lambda) * softplus(W_a x + b_a)`.
    pub decay_scale: Param,
    /// `W_b`: one write-strength logit per head.
    pub write: Linear,
    /// Depthwise taps, `[2 H d_k + H d_v, conv_size]`; column `j` multiplies
    /// the row `j` positions back. Channels are `q | k | v`.
    pub conv: Param,
    /// `W_g1` (`d_model -> gate_rank`) and `W_g2` (`gate_rank -> H d_v`).
    pub gate_down: Linear,
    pub gate_up: Linear,
    /// Per-head output norm, shared by the heads.
    pub output_norm: RmsNorm,
    /// `W_o`.
    pub output: Linear,
}

/// What a decoding session keeps for one Gated DeltaNet layer.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaState {
    /// `S` per head, `d_v x d_k`.
    pub heads: Vec<Matrix>,
    /// The last `conv_size - 1` pre-convolution rows, zero before the start.
    pub conv_tail: Matrix,
    /// Positions seen.
    pub len: usize,
    /// While recording, `(len, heads, conv_tail)` after every position fed.
    /// A speculative decoder restores one of them to drop rejected drafts.
    pub(crate) snapshots: Option<Vec<(usize, Vec<Matrix>, Matrix)>>,
}

/// What [`GatedDeltaNet::backward`] needs from a training forward. One state
/// per chunk start; nothing per token.
#[derive(Clone, Debug)]
pub struct GatedDeltaCache {
    input: Matrix,
    seq_len: usize,
    valid: Option<Vec<bool>>,
    features: Features,
    o: Matrix,
    normed: Matrix,
    gate: Matrix,
    gate_hidden: Matrix,
    gated: Matrix,
    starts: Vec<Matrix>,
    /// Per sequence, the convolution tail a carried chunk started from.
    history: Option<Vec<Matrix>>,
}

/// Everything between the input projections and the recurrence.
#[derive(Clone, Debug)]
pub(crate) struct Features {
    /// `q | k | v` before the convolution.
    pub(crate) pre: Matrix,
    /// The convolution output before SiLU (equal to `pre` without one).
    pub(crate) conv: Matrix,
    pub(crate) q: Matrix,
    pub(crate) q_norms: Vec<f32>,
    pub(crate) k: Matrix,
    pub(crate) k_norms: Vec<f32>,
    pub(crate) v: Matrix,
    /// `[rows, H]`.
    pub(crate) beta: Matrix,
    pub(crate) decay_logit: Matrix,
    pub(crate) log_alpha: Matrix,
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

pub(crate) fn normal(rng: &mut StdRng, std: f32) -> f32 {
    let u: f32 = rng.r#gen::<f32>().max(1e-12);
    let w: f32 = rng.r#gen();
    std * (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * w).cos()
}

pub(crate) fn columns(matrix: &Matrix, start: usize, width: usize) -> Matrix {
    let mut out = Matrix::new(matrix.rows, width);
    for row in 0..matrix.rows {
        out.row_mut(row)
            .copy_from_slice(&matrix.row(row)[start..start + width]);
    }
    out
}

/// Rows `start..start + count` of columns `col..col + width`.
pub(crate) fn block(m: &Matrix, start: usize, count: usize, col: usize, width: usize) -> Matrix {
    let mut out = Matrix::new(count, width);
    for row in 0..count {
        out.row_mut(row)
            .copy_from_slice(&m.row(start + row)[col..col + width]);
    }
    out
}

pub(crate) fn put(m: &mut Matrix, start: usize, col: usize, part: &Matrix) {
    for row in 0..part.rows {
        m.row_mut(start + row)[col..col + part.cols].copy_from_slice(part.row(row));
    }
}

pub(crate) fn concat_columns(parts: &[&Matrix]) -> Matrix {
    let rows = parts[0].rows;
    let width = parts.iter().map(|p| p.cols).sum();
    let mut out = Matrix::new(rows, width);
    let mut col = 0;
    for part in parts {
        put(&mut out, 0, col, part);
        col += part.cols;
    }
    out
}

/// The recurrence over one sequence of one head, from `state`, which is left
/// at the final state. A row with `beta = 0` and `log_alpha = 0` leaves the
/// state unchanged.
pub(crate) fn recurrence(
    q: &Matrix,
    k: &Matrix,
    v: &Matrix,
    beta: &[f32],
    log_alpha: &[f32],
    state: &mut Matrix,
) -> Matrix {
    let (value_dim, key_dim) = (state.rows, state.cols);
    let mut output = Matrix::new(q.rows, value_dim);
    for t in 0..q.rows {
        let alpha = log_alpha[t].exp();
        let (key, query) = (k.row(t), q.row(t));
        for j in 0..value_dim {
            let row = &mut state.data[j * key_dim..(j + 1) * key_dim];
            for value in row.iter_mut() {
                *value *= alpha;
            }
            let recalled = crate::matrix::dot(row, key);
            let delta = beta[t] * (v.data[t * value_dim + j] - recalled);
            for (value, &kk) in row.iter_mut().zip(key) {
                *value += delta * kk;
            }
            output.data[t * value_dim + j] = crate::matrix::dot(row, query);
        }
    }
    output
}

fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::new(a.rows, b.cols);
    a.dot(b, &mut out);
    out
}

/// `a b^T`.
fn matmul_nt(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::new(a.rows, b.rows);
    a.dot_rhs_transposed(b, &mut out);
    out
}

/// `a^T b`.
fn matmul_tn(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::new(a.cols, b.cols);
    a.dot_self_transposed(b, &mut out);
    out
}

fn scale_rows(m: &Matrix, factors: &[f32]) -> Matrix {
    let mut out = m.clone();
    for (row, &factor) in out.data.chunks_mut(m.cols.max(1)).zip(factors) {
        row.iter_mut().for_each(|x| *x *= factor);
    }
    out
}

fn add_into(target: &mut Matrix, source: &Matrix) {
    for (t, s) in target.data.iter_mut().zip(&source.data) {
        *t += s;
    }
}

/// One chunk of the chunked form, everything its backward pass reuses.
/// `rustingbrainupdate.md`, Phase 3, "Chunked form", names the quantities.
pub(crate) struct Chunk {
    pub(crate) gamma: Vec<f32>,
    /// `Gamma[t, i] = gamma_t / gamma_i`, lower triangle.
    pub(crate) big: Matrix,
    pub(crate) g: Matrix,
    pub(crate) a: Matrix,
    pub(crate) n: Matrix,
    pub(crate) u: Matrix,
    pub(crate) w: Matrix,
    pub(crate) d: Matrix,
    pub(crate) m: Matrix,
    /// `Q S_0^T`.
    pub(crate) qs: Matrix,
    /// `gamma_C / gamma_t`.
    pub(crate) e: Vec<f32>,
    pub(crate) o: Matrix,
    pub(crate) end_state: Matrix,
}

pub(crate) fn chunk_forward(
    q: &Matrix,
    k: &Matrix,
    v: &Matrix,
    beta: &[f32],
    log_alpha: &[f32],
    start: &Matrix,
) -> Chunk {
    use crate::gated_delta_math::{decay_matrix, unit_lower_solve};
    let size = q.rows;
    let (gamma, big) = decay_matrix(log_alpha);
    let g = matmul_nt(k, k);
    let a = matmul_nt(q, k);
    let mut n = Matrix::new(size, size);
    let mut m = Matrix::new(size, size);
    for t in 0..size {
        for i in 0..=t {
            let index = t * size + i;
            if i < t {
                n.data[index] = g.data[index] * big.data[index];
            }
            m.data[index] = a.data[index] * big.data[index];
        }
    }
    let u = unit_lower_solve(&n, beta, &scale_rows(v, beta));
    let beta_gamma: Vec<f32> = beta.iter().zip(&gamma).map(|(b, g)| b * g).collect();
    let w = unit_lower_solve(&n, beta, &scale_rows(k, &beta_gamma));
    let mut d = u.clone();
    let ws = matmul_nt(&w, start);
    d.data.iter_mut().zip(&ws.data).for_each(|(x, y)| *x -= y);
    let qs = matmul_nt(q, start);
    let mut o = scale_rows(&qs, &gamma);
    add_into(&mut o, &matmul(&m, &d));
    let last = size - 1;
    let e: Vec<f32> = (0..size).map(|t| big.data[last * size + t]).collect();
    let mut end_state = start.clone();
    end_state.data.iter_mut().for_each(|x| *x *= gamma[last]);
    add_into(&mut end_state, &matmul_tn(&d, &scale_rows(k, &e)));
    Chunk {
        gamma,
        big,
        g,
        a,
        n,
        u,
        w,
        d,
        m,
        qs,
        e,
        o,
        end_state,
    }
}

/// Gradients of one chunk: `(dQ, dK, dV, dbeta, dlog_alpha, dS_0)` from `dO`
/// and the gradient of the state it hands on.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_backward(
    chunk: &Chunk,
    q: &Matrix,
    k: &Matrix,
    v: &Matrix,
    beta: &[f32],
    start: &Matrix,
    grad_o: &Matrix,
    grad_end: &Matrix,
) -> (Matrix, Matrix, Matrix, Vec<f32>, Vec<f32>, Matrix) {
    use crate::gated_delta_math::{decay_matrix_backward, unit_lower_solve_backward};
    let size = q.rows;
    let last = size - 1;
    let gamma = &chunk.gamma;
    let mut grad_gamma = vec![0.0f32; size];
    let mut grad_big = Matrix::new(size, size);
    let mut grad_beta = vec![0.0f32; size];

    // S_C = gamma_C S_0 + D^T diag(e) K.
    let mut grad_start = grad_end.clone();
    grad_start.data.iter_mut().for_each(|x| *x *= gamma[last]);
    grad_gamma[last] += crate::matrix::dot(&grad_end.data, &start.data);
    let mut grad_d = matmul_nt(&scale_rows(k, &chunk.e), grad_end);
    let grad_p = matmul(&chunk.d, grad_end);
    let mut grad_k = scale_rows(&grad_p, &chunk.e);
    for t in 0..size {
        grad_big.data[last * size + t] += crate::matrix::dot(grad_p.row(t), k.row(t));
    }

    // O = diag(gamma) Q S_0^T + M D.
    for t in 0..size {
        grad_gamma[t] += crate::matrix::dot(grad_o.row(t), chunk.qs.row(t));
    }
    let gamma_grad_o = scale_rows(grad_o, gamma);
    let mut grad_q = matmul(&gamma_grad_o, start);
    add_into(&mut grad_start, &matmul_tn(&gamma_grad_o, q));
    let grad_m = matmul_nt(grad_o, &chunk.d);
    add_into(&mut grad_d, &matmul_tn(&chunk.m, grad_o));

    // M = lower(A * Gamma), A = Q K^T.
    let mut grad_a = Matrix::new(size, size);
    for t in 0..size {
        for i in 0..=t {
            let index = t * size + i;
            grad_a.data[index] = grad_m.data[index] * chunk.big.data[index];
            grad_big.data[index] += grad_m.data[index] * chunk.a.data[index];
        }
    }
    add_into(&mut grad_q, &matmul(&grad_a, k));
    add_into(&mut grad_k, &matmul_tn(&grad_a, q));

    // D = U - W^ S_0^T.
    let mut grad_w = matmul(&grad_d, start);
    grad_w.data.iter_mut().for_each(|x| *x = -*x);
    let mut grad_from_w = matmul_tn(&grad_d, &chunk.w);
    grad_from_w.data.iter_mut().for_each(|x| *x = -*x);
    add_into(&mut grad_start, &grad_from_w);

    // W^ = L^-1 diag(beta gamma) K.
    let (grad_n_w, grad_beta_w, grad_rhs_w) =
        unit_lower_solve_backward(&chunk.n, beta, &chunk.w, &grad_w);
    for t in 0..size {
        let along = crate::matrix::dot(grad_rhs_w.row(t), k.row(t));
        grad_beta[t] += grad_beta_w[t] + gamma[t] * along;
        grad_gamma[t] += beta[t] * along;
        let factor = beta[t] * gamma[t];
        for (g, &r) in grad_k.row_mut(t).iter_mut().zip(grad_rhs_w.row(t)) {
            *g += factor * r;
        }
    }

    // U = L^-1 diag(beta) V.
    let (grad_n_u, grad_beta_u, grad_rhs_u) =
        unit_lower_solve_backward(&chunk.n, beta, &chunk.u, &grad_d);
    for t in 0..size {
        grad_beta[t] += grad_beta_u[t] + crate::matrix::dot(grad_rhs_u.row(t), v.row(t));
    }
    let grad_v = scale_rows(&grad_rhs_u, beta);

    // N = strict_lower(G * Gamma), G = K K^T.
    let mut grad_g = Matrix::new(size, size);
    for t in 0..size {
        for i in 0..t {
            let index = t * size + i;
            let grad_n = grad_n_u.data[index] + grad_n_w.data[index];
            grad_g.data[index] = grad_n * chunk.big.data[index];
            grad_big.data[index] += grad_n * chunk.g.data[index];
        }
    }
    let mut symmetric = grad_g.clone();
    for t in 0..size {
        for i in 0..size {
            symmetric.data[t * size + i] += grad_g.data[i * size + t];
        }
    }
    add_into(&mut grad_k, &matmul(&symmetric, k));

    let grad_log_alpha = decay_matrix_backward(gamma, &chunk.big, &grad_gamma, &grad_big);
    (
        grad_q,
        grad_k,
        grad_v,
        grad_beta,
        grad_log_alpha,
        grad_start,
    )
}

impl GatedDeltaState {
    /// Back to the empty state, as [`GatedDeltaNet::new_state`] made it.
    pub fn reset(&mut self) {
        self.heads.iter_mut().for_each(Matrix::zeros);
        self.conv_tail.zeros();
        self.len = 0;
    }
}

impl GatedDeltaNet {
    pub fn new(config: &GatedDeltaConfig, d_model: usize, rng: &mut StdRng) -> Self {
        let heads = config.n_heads;
        let keys = heads * config.key_dim;
        let values = heads * config.value_dim;
        let small = |rows: usize, cols: usize, rng: &mut StdRng| {
            Param::new(Matrix::from_vec(
                rows,
                cols,
                (0..rows * cols).map(|_| normal(rng, 0.02)).collect(),
            ))
        };
        let query = Linear::new(d_model, keys, rng);
        let key = Linear::new(d_model, keys, rng);
        let value = Linear::new(d_model, values, rng);
        let decay = Linear {
            weight: small(heads, d_model, rng),
            lora: None,
        };
        let write = Linear {
            weight: small(heads, d_model, rng),
            lora: None,
        };
        // Decay times log-uniform from 0.001 to 0.1: softplus(b_a) = tau, so
        // alpha = exp(-tau) runs from about 0.999 down to 0.905.
        let decay_bias = (0..heads)
            .map(|h| {
                let fraction = if heads > 1 {
                    h as f32 / (heads - 1) as f32
                } else {
                    0.0
                };
                let tau = (0.001f32.ln() + fraction * (0.1f32.ln() - 0.001f32.ln())).exp();
                tau.exp_m1().ln()
            })
            .collect();
        let mut conv = small(2 * keys + values, config.conv_size, rng);
        if config.conv_size > 0 {
            for c in 0..conv.value.rows {
                conv.value.data[c * config.conv_size] += 1.0;
            }
        }
        Self {
            config: config.clone(),
            query,
            key,
            value,
            decay,
            decay_bias: Param::new(Matrix::from_vec(1, heads, decay_bias)),
            decay_scale: Param::zeros(1, heads),
            write,
            conv,
            gate_down: Linear::new(d_model, config.gate_rank, rng),
            gate_up: Linear::new(config.gate_rank, values, rng),
            output_norm: RmsNorm::new(config.value_dim, NORM_EPS),
            output: Linear::new(values, d_model, rng),
        }
    }

    pub fn d_model(&self) -> usize {
        self.query.in_features()
    }

    pub fn num_parameters(&self) -> usize {
        let linears = [
            &self.query,
            &self.key,
            &self.value,
            &self.decay,
            &self.write,
            &self.gate_down,
            &self.gate_up,
            &self.output,
        ];
        linears.iter().map(|l| l.weight.len()).sum::<usize>()
            + self.decay_bias.len()
            + self.decay_scale.len()
            + self.conv.len()
            + self.output_norm.weight.len()
    }

    /// In the order checkpoints and optimizer state store them.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut params = Vec::new();
        params.extend(self.query.params_mut());
        params.extend(self.key.params_mut());
        params.extend(self.value.params_mut());
        params.extend(self.decay.params_mut());
        params.push(&mut self.decay_bias);
        params.push(&mut self.decay_scale);
        params.extend(self.write.params_mut());
        params.push(&mut self.conv);
        params.extend(self.gate_down.params_mut());
        params.extend(self.gate_up.params_mut());
        params.extend(self.output_norm.params_mut());
        params.extend(self.output.params_mut());
        params
    }

    pub(crate) fn linears_mut(&mut self) -> Vec<&mut Linear> {
        vec![
            &mut self.query,
            &mut self.key,
            &mut self.value,
            &mut self.decay,
            &mut self.write,
            &mut self.gate_down,
            &mut self.gate_up,
            &mut self.output,
        ]
    }

    pub fn new_state(&self) -> GatedDeltaState {
        let c = &self.config;
        GatedDeltaState {
            heads: vec![Matrix::new(c.value_dim, c.key_dim); c.n_heads],
            conv_tail: Matrix::new(
                c.conv_size.saturating_sub(1),
                c.n_heads * (2 * c.key_dim + c.value_dim),
            ),
            len: 0,
            snapshots: None,
        }
    }

    fn check_input(&self, input: &Matrix) -> Result<(), NetworkError> {
        if input.cols != self.d_model() {
            return Err(NetworkError::InvalidInput {
                expected: self.d_model(),
                actual: input.cols,
            });
        }
        Ok(())
    }

    /// Input projections, convolution, SiLU, L2 norm and the gates. `history`
    /// holds, per sequence, pre-convolution rows that precede its rows.
    pub(crate) fn features(
        &self,
        input: &Matrix,
        history: Option<&[Matrix]>,
        seq_len: usize,
        valid: Option<&[bool]>,
    ) -> Features {
        let c = &self.config;
        let keys = c.n_heads * c.key_dim;
        let values = c.n_heads * c.value_dim;
        let pre = concat_columns(&[
            &self.query.forward(input),
            &self.key.forward(input),
            &self.value.forward(input),
        ]);
        let (conv, act) = if c.conv_size == 0 {
            (pre.clone(), pre.clone())
        } else {
            let conv = match history {
                Some(history) => carried_conv(&pre, &self.conv.value, seq_len, valid, history),
                None => masked_conv(&pre, &self.conv.value, seq_len, valid),
            };
            let mut act = conv.clone();
            act.data.iter_mut().for_each(|x| *x = silu(*x));
            (conv, act)
        };
        let (q, q_norms) = l2_normalize_heads(&columns(&act, 0, keys), c.key_dim);
        let (k, k_norms) = l2_normalize_heads(&columns(&act, keys, keys), c.key_dim);
        let v = columns(&act, 2 * keys, values);

        let mut beta = self.write.forward(input);
        beta.data.iter_mut().for_each(|x| *x = sigmoid(*x));
        let mut decay_logit = self.decay.forward(input);
        let mut log_alpha = Matrix::new(input.rows, c.n_heads);
        for row in 0..input.rows {
            for h in 0..c.n_heads {
                let index = row * c.n_heads + h;
                decay_logit.data[index] += self.decay_bias.value.data[h];
                log_alpha.data[index] =
                    -self.decay_scale.value.data[h].exp() * softplus(decay_logit.data[index]);
            }
        }
        Features {
            pre,
            conv,
            q,
            q_norms,
            k,
            k_norms,
            v,
            beta,
            decay_logit,
            log_alpha,
        }
    }

    /// Per-head `beta` and `log alpha` over rows `start..start + count`, with
    /// padding rows set to leave the state alone.
    fn gates(
        &self,
        f: &Features,
        layout: &Layout<'_>,
        start: usize,
        count: usize,
        head: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let heads = self.config.n_heads;
        (start..start + count)
            .map(|row| {
                if layout.is_valid(row) {
                    (
                        f.beta.data[row * heads + head],
                        f.log_alpha.data[row * heads + head],
                    )
                } else {
                    (0.0, 0.0)
                }
            })
            .unzip()
    }

    /// The per-head outputs `o_t`, `[rows, H d_v]`, by the token-by-token
    /// recurrence. Padding rows output zero.
    fn mix_sequential(&self, f: &Features, layout: &Layout<'_>) -> Matrix {
        let c = &self.config;
        let rows = f.q.rows;
        let seq_len = layout.seq_len(rows);
        let mut o = Matrix::new(rows, c.n_heads * c.value_dim);
        for start in (0..rows).step_by(seq_len) {
            for h in 0..c.n_heads {
                let (beta, log_alpha) = self.gates(f, layout, start, seq_len, h);
                let mut state = Matrix::new(c.value_dim, c.key_dim);
                let out = recurrence(
                    &block(&f.q, start, seq_len, h * c.key_dim, c.key_dim),
                    &block(&f.k, start, seq_len, h * c.key_dim, c.key_dim),
                    &block(&f.v, start, seq_len, h * c.value_dim, c.value_dim),
                    &beta,
                    &log_alpha,
                    &mut state,
                );
                put(&mut o, start, h * c.value_dim, &out);
            }
        }
        zero_padding(&mut o, layout);
        o
    }

    /// The per-head outputs by the chunked form, the state at the start of
    /// every chunk, indexed `(sequence * H + head) * chunks + chunk`, and the
    /// end states, `sequence * H + head`. Each sequence starts from
    /// `initial[sequence]`, zero without.
    fn mix_chunked(
        &self,
        f: &Features,
        layout: &Layout<'_>,
        initial: Option<&[&[Matrix]]>,
    ) -> (Matrix, Vec<Matrix>, Vec<Matrix>) {
        let c = &self.config;
        let rows = f.q.rows;
        let seq_len = layout.seq_len(rows);
        let chunk = c.chunk.max(1);
        let mut o = Matrix::new(rows, c.n_heads * c.value_dim);
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        for start in (0..rows).step_by(seq_len) {
            for h in 0..c.n_heads {
                let mut state = match initial {
                    Some(initial) => initial[start / seq_len][h].clone(),
                    None => Matrix::new(c.value_dim, c.key_dim),
                };
                for offset in (0..seq_len).step_by(chunk) {
                    let row = start + offset;
                    let count = chunk.min(seq_len - offset);
                    let (beta, log_alpha) = self.gates(f, layout, row, count, h);
                    let result = chunk_forward(
                        &block(&f.q, row, count, h * c.key_dim, c.key_dim),
                        &block(&f.k, row, count, h * c.key_dim, c.key_dim),
                        &block(&f.v, row, count, h * c.value_dim, c.value_dim),
                        &beta,
                        &log_alpha,
                        &state,
                    );
                    put(&mut o, row, h * c.value_dim, &result.o);
                    starts.push(std::mem::replace(&mut state, result.end_state));
                }
                ends.push(state);
            }
        }
        zero_padding(&mut o, layout);
        (o, starts, ends)
    }

    /// Chunked form. The training path.
    pub fn forward_train(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
    ) -> Result<(Matrix, GatedDeltaCache), NetworkError> {
        self.check_input(input)?;
        layout.check(input.rows)?;
        let seq_len = layout.seq_len(input.rows);
        let features = self.features(input, None, seq_len, layout.valid);
        let (o, starts, _) = self.mix_chunked(&features, &layout, None);
        let (output, normed, gate, gate_hidden, gated) = self.finish(input, &o);
        Ok((
            output,
            GatedDeltaCache {
                input: input.clone(),
                seq_len,
                valid: layout.valid.map(<[bool]>::to_vec),
                features,
                o,
                normed,
                gate,
                gate_hidden,
                gated,
                starts,
                history: None,
            },
        ))
    }

    /// [`forward_train`](Self::forward_train) for the next chunk of each
    /// sequence, continuing from `states[s]` (recurrent state and
    /// convolution tail) and advancing it as
    /// [`forward_cached`](Self::forward_cached) would; an invalid row
    /// leaves it alone. The carried state is a constant to
    /// [`backward`](Self::backward).
    pub(crate) fn forward_train_carried(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
        states: &mut [&mut GatedDeltaState],
    ) -> Result<(Matrix, GatedDeltaCache), NetworkError> {
        self.check_input(input)?;
        layout.check(input.rows)?;
        let seq_len = layout.seq_len(input.rows);
        if states.len() * seq_len != input.rows {
            return Err(NetworkError::InvalidConfig(format!(
                "a carried chunk needs one state per sequence, got {} for {}",
                states.len(),
                input.rows / seq_len.max(1)
            )));
        }
        let history: Vec<Matrix> = states.iter().map(|s| s.conv_tail.clone()).collect();
        let features = self.features(
            input,
            (self.config.conv_size > 0).then_some(&history[..]),
            seq_len,
            layout.valid,
        );
        let initial: Vec<&[Matrix]> = states.iter().map(|s| &s.heads[..]).collect();
        let (o, starts, ends) = self.mix_chunked(&features, &layout, Some(&initial));
        let heads = self.config.n_heads;
        for (sequence, (state, ends)) in states.iter_mut().zip(ends.chunks(heads)).enumerate() {
            state.heads = ends.to_vec();
            let rows: Vec<usize> = (sequence * seq_len..(sequence + 1) * seq_len)
                .filter(|&row| layout.is_valid(row))
                .collect();
            let joined = [
                state.conv_tail.data.as_slice(),
                &gather_rows(&features.pre, &rows).data,
            ]
            .concat();
            let keep = state.conv_tail.data.len();
            state.conv_tail.data = joined[joined.len() - keep..].to_vec();
            state.len += seq_len;
        }
        let (output, normed, gate, gate_hidden, gated) = self.finish(input, &o);
        Ok((
            output,
            GatedDeltaCache {
                input: input.clone(),
                seq_len,
                valid: layout.valid.map(<[bool]>::to_vec),
                features,
                o,
                normed,
                gate,
                gate_hidden,
                gated,
                starts,
                history: Some(history).filter(|_| self.config.conv_size > 0),
            },
        ))
    }

    /// Accumulates every weight gradient and returns `dL/dinput`. Recomputes
    /// each chunk from its stored start state, last chunk first.
    pub fn backward(
        &mut self,
        cache: &GatedDeltaCache,
        grad_output: &Matrix,
    ) -> Result<Matrix, NetworkError> {
        if (grad_output.rows, grad_output.cols) != (cache.input.rows, self.d_model()) {
            return Err(NetworkError::InvalidInput {
                expected: cache.input.rows * self.d_model(),
                actual: grad_output.data.len(),
            });
        }
        let c = self.config.clone();
        let (heads, dk, dv) = (c.n_heads, c.key_dim, c.value_dim);
        let keys = heads * dk;
        let rows = cache.input.rows;
        let input = &cache.input;
        let f = &cache.features;
        let layout = Layout {
            seq_len: Some(cache.seq_len),
            valid: cache.valid.as_deref(),
        };

        // out = W_o (norm(o) * sigmoid(W_g2 W_g1 x)).
        let grad_gated = self.output.backward(&cache.gated, grad_output);
        let mut grad_normed = grad_gated.clone();
        let mut grad_gate_logit = grad_gated;
        for i in 0..grad_normed.data.len() {
            let gate = cache.gate.data[i];
            grad_normed.data[i] *= gate;
            grad_gate_logit.data[i] *= cache.normed.data[i] * gate * (1.0 - gate);
        }
        let grad_hidden = self.gate_up.backward(&cache.gate_hidden, &grad_gate_logit);
        let mut grad_input = self.gate_down.backward(input, &grad_hidden);
        let per_head = |m: &Matrix| Matrix::from_vec(rows * heads, dv, m.data.clone());
        let grad_o = self
            .output_norm
            .backward(&per_head(&cache.o), &per_head(&grad_normed));
        let mut grad_o = Matrix::from_vec(rows, heads * dv, grad_o.data);
        zero_padding(&mut grad_o, &layout);

        // The recurrence, chunk by chunk from the last.
        let mut grad_q = Matrix::new(rows, keys);
        let mut grad_k = Matrix::new(rows, keys);
        let mut grad_v = Matrix::new(rows, heads * dv);
        let mut grad_beta = Matrix::new(rows, heads);
        let mut grad_log_alpha = Matrix::new(rows, heads);
        let seq_len = cache.seq_len;
        let chunk = c.chunk.max(1);
        let chunks = seq_len.div_ceil(chunk);
        for (sequence, start) in (0..rows).step_by(seq_len).enumerate() {
            for h in 0..heads {
                let mut grad_state = Matrix::new(dv, dk);
                for index in (0..chunks).rev() {
                    let row = start + index * chunk;
                    let count = chunk.min(seq_len - index * chunk);
                    let (beta, log_alpha) = self.gates(f, &layout, row, count, h);
                    let q = block(&f.q, row, count, h * dk, dk);
                    let k = block(&f.k, row, count, h * dk, dk);
                    let v = block(&f.v, row, count, h * dv, dv);
                    let state = &cache.starts[(sequence * heads + h) * chunks + index];
                    let recomputed = chunk_forward(&q, &k, &v, &beta, &log_alpha, state);
                    let (dq, dk_, dv_, dbeta, dlog_alpha, dstate) = chunk_backward(
                        &recomputed,
                        &q,
                        &k,
                        &v,
                        &beta,
                        state,
                        &block(&grad_o, row, count, h * dv, dv),
                        &grad_state,
                    );
                    put(&mut grad_q, row, h * dk, &dq);
                    put(&mut grad_k, row, h * dk, &dk_);
                    put(&mut grad_v, row, h * dv, &dv_);
                    for t in 0..count {
                        if layout.is_valid(row + t) {
                            grad_beta.data[(row + t) * heads + h] = dbeta[t];
                            grad_log_alpha.data[(row + t) * heads + h] = dlog_alpha[t];
                        }
                    }
                    grad_state = dstate;
                }
            }
        }

        // beta = sigmoid(W_b x); log alpha = -exp(lambda) softplus(W_a x + b_a).
        for i in 0..grad_beta.data.len() {
            let beta = f.beta.data[i];
            grad_beta.data[i] *= beta * (1.0 - beta);
        }
        let mut grad_decay_logit = grad_log_alpha;
        let mut grad_bias = vec![0.0f32; heads];
        let mut grad_scale = vec![0.0f32; heads];
        for row in 0..rows {
            for h in 0..heads {
                let i = row * heads + h;
                let grad = grad_decay_logit.data[i];
                grad_scale[h] += grad * f.log_alpha.data[i];
                grad_decay_logit.data[i] =
                    grad * -self.decay_scale.value.data[h].exp() * sigmoid(f.decay_logit.data[i]);
                grad_bias[h] += grad_decay_logit.data[i];
            }
        }
        accumulate(&mut self.decay_bias, &grad_bias);
        accumulate(&mut self.decay_scale, &grad_scale);
        add_into(&mut grad_input, &self.write.backward(input, &grad_beta));
        add_into(
            &mut grad_input,
            &self.decay.backward(input, &grad_decay_logit),
        );

        // L2 norm, SiLU, convolution, projections.
        use crate::gated_delta_math::l2_normalize_heads_backward;
        let grad_act = concat_columns(&[
            &l2_normalize_heads_backward(&f.q, &f.q_norms, &grad_q, dk),
            &l2_normalize_heads_backward(&f.k, &f.k_norms, &grad_k, dk),
            &grad_v,
        ]);
        let grad_pre = if c.conv_size == 0 {
            grad_act
        } else {
            let mut grad_conv = grad_act;
            for (g, &x) in grad_conv.data.iter_mut().zip(&f.conv.data) {
                *g *= silu_derivative(x);
            }
            let (grad_pre, grad_taps) = match &cache.history {
                Some(history) => carried_conv_backward(
                    &f.pre,
                    &self.conv.value,
                    &grad_conv,
                    seq_len,
                    cache.valid.as_deref(),
                    history,
                ),
                None => masked_conv_backward(
                    &f.pre,
                    &self.conv.value,
                    &grad_conv,
                    seq_len,
                    cache.valid.as_deref(),
                ),
            };
            accumulate(&mut self.conv, &grad_taps.data);
            grad_pre
        };
        let values = heads * dv;
        for (linear, offset, width) in [
            (&mut self.query, 0, keys),
            (&mut self.key, keys, keys),
            (&mut self.value, 2 * keys, values),
        ] {
            let grad = linear.backward(input, &columns(&grad_pre, offset, width));
            add_into(&mut grad_input, &grad);
        }
        Ok(grad_input)
    }

    /// Output norm, gate and projection: `(out, normed, gate, gate_hidden, gated)`.
    fn finish(&self, input: &Matrix, o: &Matrix) -> (Matrix, Matrix, Matrix, Matrix, Matrix) {
        let dv = self.config.value_dim;
        let heads = Matrix::from_vec(o.rows * self.config.n_heads, dv, o.data.clone());
        let normed = self.output_norm.forward(&heads);
        let normed = Matrix::from_vec(o.rows, o.cols, normed.data);
        let hidden = self.gate_down.forward(input);
        let mut gate = self.gate_up.forward(&hidden);
        gate.data.iter_mut().for_each(|x| *x = sigmoid(*x));
        let mut gated = normed.clone();
        for (y, g) in gated.data.iter_mut().zip(&gate.data) {
            *y *= g;
        }
        (self.output.forward(&gated), normed, gate, hidden, gated)
    }

    /// Token-by-token recurrence. The definition; used by tests and decode.
    pub fn forward_sequential(
        &self,
        input: &Matrix,
        layout: Layout<'_>,
    ) -> Result<Matrix, NetworkError> {
        self.check_input(input)?;
        layout.check(input.rows)?;
        let f = self.features(input, None, layout.seq_len(input.rows), layout.valid);
        let o = self.mix_sequential(&f, &layout);
        Ok(self.finish(input, &o).0)
    }

    /// Continues the sequence in `state` by `input`'s rows.
    pub fn forward_cached(
        &self,
        input: &Matrix,
        state: &mut GatedDeltaState,
    ) -> Result<Matrix, NetworkError> {
        self.check_input(input)?;
        if state.snapshots.is_some() && input.rows > 1 {
            // One row at a time, so there is a state after each of them.
            let mut output = Matrix::new(input.rows, input.cols);
            for row in 0..input.rows {
                let one = Matrix::from_vec(1, input.cols, input.row(row).to_vec());
                let out = self.forward_cached(&one, state)?;
                output.row_mut(row).copy_from_slice(out.row(0));
            }
            return Ok(output);
        }
        let c = &self.config;
        let history = (c.conv_size > 0).then_some(std::slice::from_ref(&state.conv_tail));
        let f = self.features(input, history, input.rows, None);
        if c.conv_size > 1 {
            let joined = [state.conv_tail.data.as_slice(), &f.pre.data].concat();
            let keep = state.conv_tail.data.len();
            state.conv_tail.data = joined[joined.len() - keep..].to_vec();
        }
        let mut o = Matrix::new(input.rows, c.n_heads * c.value_dim);
        for h in 0..c.n_heads {
            let log_alpha: Vec<f32> = (0..input.rows)
                .map(|row| f.log_alpha.data[row * c.n_heads + h])
                .collect();
            let beta: Vec<f32> = (0..input.rows)
                .map(|row| f.beta.data[row * c.n_heads + h])
                .collect();
            let out = recurrence(
                &columns(&f.q, h * c.key_dim, c.key_dim),
                &columns(&f.k, h * c.key_dim, c.key_dim),
                &columns(&f.v, h * c.value_dim, c.value_dim),
                &beta,
                &log_alpha,
                &mut state.heads[h],
            );
            put(&mut o, 0, h * c.value_dim, &out);
        }
        state.len += input.rows;
        if let Some(snapshots) = &mut state.snapshots {
            snapshots.push((state.len, state.heads.clone(), state.conv_tail.clone()));
        }
        Ok(self.finish(input, &o).0)
    }
}

fn accumulate(param: &mut Param, grad: &[f32]) {
    if !param.is_frozen() {
        for (slot, g) in param.grad.data.iter_mut().zip(grad) {
            *slot += g;
        }
    }
}

/// The causal convolution over each sequence's valid rows alone, as if the
/// invalid ones were not there: a valid row reads the valid rows before it,
/// which is what a decoder that never feeds the invalid ones keeps in its
/// tail. Invalid rows come out zero.
fn masked_conv(pre: &Matrix, taps: &Matrix, seq_len: usize, valid: Option<&[bool]>) -> Matrix {
    let Some(valid) = valid else {
        return depthwise_causal_conv(pre, taps, seq_len);
    };
    let mut output = Matrix::new(pre.rows, pre.cols);
    for rows in valid_rows(valid, seq_len) {
        let conv = depthwise_causal_conv(&gather_rows(pre, &rows), taps, rows.len().max(1));
        scatter_rows(&mut output, &rows, &conv);
    }
    output
}

/// `(dpre, dtaps)` for [`masked_conv`].
fn masked_conv_backward(
    pre: &Matrix,
    taps: &Matrix,
    grad_output: &Matrix,
    seq_len: usize,
    valid: Option<&[bool]>,
) -> (Matrix, Matrix) {
    use crate::gated_delta_math::depthwise_causal_conv_backward;
    let Some(valid) = valid else {
        return depthwise_causal_conv_backward(pre, taps, grad_output, seq_len);
    };
    let mut grad_pre = Matrix::new(pre.rows, pre.cols);
    let mut grad_taps = Matrix::new(taps.rows, taps.cols);
    for rows in valid_rows(valid, seq_len) {
        let (grad, taps_grad) = depthwise_causal_conv_backward(
            &gather_rows(pre, &rows),
            taps,
            &gather_rows(grad_output, &rows),
            rows.len().max(1),
        );
        scatter_rows(&mut grad_pre, &rows, &grad);
        add_into(&mut grad_taps, &taps_grad);
    }
    (grad_pre, grad_taps)
}

/// [`masked_conv`] with each sequence's valid rows after `history[s]`, the
/// pre-convolution rows before them in that sequence.
fn carried_conv(
    pre: &Matrix,
    taps: &Matrix,
    seq_len: usize,
    valid: Option<&[bool]>,
    history: &[Matrix],
) -> Matrix {
    let mut output = Matrix::new(pre.rows, pre.cols);
    for (sequence, history) in history.iter().enumerate() {
        let rows = sequence_rows(sequence, seq_len, valid);
        let joined = join_rows(history, &gather_rows(pre, &rows));
        let full = depthwise_causal_conv(&joined, taps, joined.rows.max(1));
        let own = Matrix::from_vec(
            rows.len(),
            pre.cols,
            full.data[history.data.len()..].to_vec(),
        );
        scatter_rows(&mut output, &rows, &own);
    }
    output
}

/// `(dpre, dtaps)` for [`carried_conv`]; the history gets no gradient.
fn carried_conv_backward(
    pre: &Matrix,
    taps: &Matrix,
    grad_output: &Matrix,
    seq_len: usize,
    valid: Option<&[bool]>,
    history: &[Matrix],
) -> (Matrix, Matrix) {
    use crate::gated_delta_math::depthwise_causal_conv_backward;
    let mut grad_pre = Matrix::new(pre.rows, pre.cols);
    let mut grad_taps = Matrix::new(taps.rows, taps.cols);
    for (sequence, history) in history.iter().enumerate() {
        let rows = sequence_rows(sequence, seq_len, valid);
        let joined = join_rows(history, &gather_rows(pre, &rows));
        let grad = join_rows(
            &Matrix::new(history.rows, pre.cols),
            &gather_rows(grad_output, &rows),
        );
        let (grad, taps_grad) =
            depthwise_causal_conv_backward(&joined, taps, &grad, joined.rows.max(1));
        let own = Matrix::from_vec(
            rows.len(),
            pre.cols,
            grad.data[history.data.len()..].to_vec(),
        );
        scatter_rows(&mut grad_pre, &rows, &own);
        add_into(&mut grad_taps, &taps_grad);
    }
    (grad_pre, grad_taps)
}

fn sequence_rows(sequence: usize, seq_len: usize, valid: Option<&[bool]>) -> Vec<usize> {
    (sequence * seq_len..(sequence + 1) * seq_len)
        .filter(|&row| valid.is_none_or(|valid| valid[row]))
        .collect()
}

fn join_rows(top: &Matrix, bottom: &Matrix) -> Matrix {
    Matrix::from_vec(
        top.rows + bottom.rows,
        bottom.cols,
        [top.data.as_slice(), &bottom.data].concat(),
    )
}

/// The valid row indices of each sequence.
fn valid_rows(valid: &[bool], seq_len: usize) -> impl Iterator<Item = Vec<usize>> + '_ {
    (0..valid.len())
        .step_by(seq_len)
        .map(move |start| (start..start + seq_len).filter(|&row| valid[row]).collect())
}

fn gather_rows(matrix: &Matrix, rows: &[usize]) -> Matrix {
    let data = rows
        .iter()
        .flat_map(|&row| matrix.row(row))
        .copied()
        .collect();
    Matrix::from_vec(rows.len(), matrix.cols, data)
}

fn scatter_rows(target: &mut Matrix, rows: &[usize], source: &Matrix) {
    for (index, &row) in rows.iter().enumerate() {
        target.row_mut(row).copy_from_slice(source.row(index));
    }
}

fn zero_padding(o: &mut Matrix, layout: &Layout<'_>) {
    for row in 0..o.rows {
        if !layout.is_valid(row) {
            o.row_mut(row).fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gated_delta_math::tests::values;
    use rand::SeedableRng;

    pub(super) fn config(chunk: usize) -> GatedDeltaConfig {
        GatedDeltaConfig {
            n_heads: 2,
            key_dim: 3,
            value_dim: 4,
            conv_size: 4,
            gate_rank: 3,
            chunk,
        }
    }

    pub(super) fn layer(chunk: usize) -> GatedDeltaNet {
        let mut layer = GatedDeltaNet::new(&config(chunk), 12, &mut StdRng::seed_from_u64(3));
        // Stronger gates than the init, so decay and write both matter.
        for (h, (bias, scale)) in layer
            .decay_bias
            .value
            .data
            .iter_mut()
            .zip(&mut layer.decay_scale.value.data)
            .enumerate()
        {
            *bias = 0.2 * h as f32 - 0.5;
            *scale = -0.3;
        }
        for (w, v) in layer.decay.weight.value.data.iter_mut().zip(values(24, 11)) {
            *w = 0.3 * v;
        }
        layer
    }

    pub(super) fn inputs(rows: usize) -> Matrix {
        Matrix::from_vec(rows, 12, values(rows * 12, 5))
    }

    fn close(a: &Matrix, b: &Matrix, tolerance: f32) {
        assert_eq!((a.rows, a.cols), (b.rows, b.cols));
        for (index, (x, y)) in a.data.iter().zip(&b.data).enumerate() {
            assert!((x - y).abs() <= tolerance, "index {index}: {x} vs {y}");
        }
    }

    #[test]
    fn a_rejected_draft_restores_the_recurrent_state() {
        use crate::mixer::MixerState;
        let layer = layer(4);
        let rows = |from: usize, to: usize| {
            let all = inputs(7);
            Matrix::from_vec(to - from, 12, all.data[from * 12..to * 12].to_vec())
        };
        let feed = |state: &mut MixerState, input: &Matrix| match state {
            MixerState::GatedDelta(inner) => layer.forward_cached(input, inner).unwrap(),
            _ => unreachable!(),
        };
        // Three accepted positions, then four drafts of which one is kept.
        let mut decoded = MixerState::GatedDelta(layer.new_state());
        feed(&mut decoded, &rows(0, 3));
        decoded.record_snapshots();
        let verified = feed(&mut decoded, &rows(3, 7));
        decoded.truncate(4);

        let mut expected = MixerState::GatedDelta(layer.new_state());
        feed(&mut expected, &rows(0, 3));
        let one = feed(&mut expected, &rows(3, 4));
        assert_eq!(verified.row(0), one.row(0));
        let inner = |state: &MixerState| match state {
            MixerState::GatedDelta(inner) => inner.clone(),
            _ => unreachable!(),
        };
        assert_eq!(inner(&decoded), inner(&expected));
        // Decoding goes on from the restored state as from the reference.
        assert_eq!(
            feed(&mut decoded, &rows(5, 6)),
            feed(&mut expected, &rows(5, 6))
        );
        // The rows run one at a time match the batched rows.
        let mut batched = MixerState::GatedDelta(layer.new_state());
        feed(&mut batched, &rows(0, 3));
        close(&feed(&mut batched, &rows(3, 7)), &verified, 1e-5);
    }

    #[test]
    fn the_default_config_is_the_kaze_layer() {
        let layer = GatedDeltaNet::new(
            &GatedDeltaConfig::default(),
            1024,
            &mut StdRng::seed_from_u64(1),
        );
        assert_eq!(layer.num_parameters(), 5_847_312);
        assert_eq!(GatedDeltaConfig::default().num_parameters(1024), 5_847_312);
        // Decay times 0.001 .. 0.1: alpha from about 0.999 down to 0.905.
        let alpha = |h: usize| (-softplus(layer.decay_bias.value.data[h])).exp();
        assert!((alpha(0) - 0.999).abs() < 1e-4);
        assert!((alpha(7) - 0.905).abs() < 1e-3);
    }

    #[test]
    fn a_layer_with_no_decay_and_full_write_stores_and_recalls() {
        let (dk, dv) = (4, 3);
        let mut identity = Matrix::new(dk, dk);
        for i in 0..dk {
            identity.data[i * dk + i] = 1.0;
        }
        let v = Matrix::from_vec(dk, dv, values(dk * dv, 1));
        let mut state = Matrix::from_vec(dv, dk, values(dv * dk, 2));
        // Write value i under key e_i, then read each key back.
        recurrence(&identity, &identity, &v, &[1.0; 4], &[0.0; 4], &mut state);
        let mut read = state.clone();
        let mut recalled = Matrix::new(dk, dv);
        identity.dot_rhs_transposed(&read, &mut recalled);
        close(&recalled, &v, 1e-6);
        // Rewriting a key replaces its value, it does not add to it.
        let new = Matrix::from_vec(1, dv, vec![5.0, -2.0, 0.5]);
        let key = Matrix::from_vec(1, dk, vec![0.0, 1.0, 0.0, 0.0]);
        recurrence(&key, &key, &new, &[1.0], &[0.0], &mut read);
        let mut again = Matrix::new(dk, dv);
        identity.dot_rhs_transposed(&read, &mut again);
        close(&block(&again, 1, 1, 0, dv), &new, 1e-6);
        close(&block(&again, 0, 1, 0, dv), &block(&v, 0, 1, 0, dv), 1e-6);
    }

    #[test]
    fn with_beta_zero_the_state_only_decays() {
        let start = Matrix::from_vec(3, 2, values(6, 3));
        let mut state = start.clone();
        let q = Matrix::from_vec(5, 2, values(10, 4));
        let half = 0.5f32.ln();
        recurrence(
            &q,
            &q,
            &Matrix::new(5, 3),
            &[0.0; 5],
            &[half; 5],
            &mut state,
        );
        for (s, s0) in state.data.iter().zip(&start.data) {
            assert!((s - s0 / 32.0).abs() < 1e-6);
        }
    }

    #[test]
    fn step_decode_matches_the_sequential_forward() {
        let layer = layer(4);
        let input = inputs(7);
        let expected = layer.forward_sequential(&input, Layout::single(7)).unwrap();
        let mut state = layer.new_state();
        let mut rows = Vec::new();
        for (start, count) in [(0, 1), (1, 3), (4, 3)] {
            let piece = Matrix::from_vec(
                count,
                12,
                input.data[start * 12..(start + count) * 12].to_vec(),
            );
            rows.extend(layer.forward_cached(&piece, &mut state).unwrap().data);
        }
        assert_eq!(state.len, 7);
        close(&Matrix::from_vec(7, 12, rows), &expected, 1e-5);
    }

    #[test]
    fn the_future_does_not_leak() {
        let layer = layer(4);
        let input = inputs(6);
        let mut changed = input.clone();
        changed.row_mut(5).iter_mut().for_each(|x| *x += 1.0);
        let a = layer.forward_sequential(&input, Layout::single(6)).unwrap();
        let b = layer
            .forward_sequential(&changed, Layout::single(6))
            .unwrap();
        assert_eq!(&a.data[..60], &b.data[..60]);
        assert_ne!(a.row(5), b.row(5));
    }

    #[test]
    fn batched_sequences_do_not_mix() {
        let layer = layer(4);
        let input = inputs(10);
        let valid = [true, true, true, true, true, true, true, true, false, false];
        let layout = Layout {
            seq_len: Some(5),
            valid: Some(&valid),
        };
        let both = layer.forward_sequential(&input, layout).unwrap();
        let first = layer
            .forward_sequential(&block(&input, 0, 5, 0, 12), Layout::single(5))
            .unwrap();
        let second = layer
            .forward_sequential(&block(&input, 5, 3, 0, 12), Layout::single(3))
            .unwrap();
        close(&block(&both, 0, 5, 0, 12), &first, 1e-6);
        close(&block(&both, 5, 3, 0, 12), &second, 1e-6);
        assert!(both.data[8 * 12..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn chunked_forward_matches_sequential() {
        for chunk in [1, 4, 16] {
            let layer = layer(chunk);
            let input = inputs(37);
            let expected = layer
                .forward_sequential(&input, Layout::single(37))
                .unwrap();
            let (chunked, _) = layer.forward_train(&input, Layout::single(37)).unwrap();
            close(&chunked, &expected, 1e-4);
        }
    }

    #[test]
    fn chunked_forward_is_stable_under_strong_decay() {
        let mut layer = layer(64);
        // log alpha = -softplus(b) with softplus(b) = 3: alpha near 0.05.
        layer.decay.weight.value.data.fill(0.0);
        layer.decay_scale.value.data.fill(0.0);
        layer.decay_bias.value.data.fill(3.0f32.exp_m1().ln());
        let input = inputs(64);
        let expected = layer
            .forward_sequential(&input, Layout::single(64))
            .unwrap();
        let (chunked, _) = layer.forward_train(&input, Layout::single(64)).unwrap();
        assert!(chunked.data.iter().all(|x| x.is_finite()));
        close(&chunked, &expected, 1e-3);
    }

    #[test]
    fn chunked_forward_skips_padding_as_sequential_does() {
        let layer = layer(4);
        let input = inputs(10);
        let valid = [
            true, true, true, true, true, true, true, false, false, false,
        ];
        let layout = Layout {
            seq_len: Some(5),
            valid: Some(&valid),
        };
        let expected = layer.forward_sequential(&input, layout).unwrap();
        let (chunked, _) = layer.forward_train(&input, layout).unwrap();
        close(&chunked, &expected, 1e-5);
    }

    /// Weighted, so the loss tells every output element apart.
    fn loss_weights(len: usize) -> Vec<f32> {
        values(len, 77)
    }

    fn loss(layer: &GatedDeltaNet, input: &Matrix, layout: Layout<'_>) -> f32 {
        let (out, _) = layer.forward_train(input, layout).unwrap();
        out.data
            .iter()
            .zip(loss_weights(out.data.len()))
            .map(|(a, b)| a * b)
            .sum()
    }

    fn grad_of(layer: &mut GatedDeltaNet, input: &Matrix, layout: Layout<'_>) -> Matrix {
        let (out, cache) = layer.forward_train(input, layout).unwrap();
        let grad = Matrix::from_vec(out.rows, out.cols, loss_weights(out.data.len()));
        layer.backward(&cache, &grad).unwrap()
    }

    #[test]
    fn backward_matches_finite_differences() {
        // 10 rows at chunk 4: two chunk boundaries.
        let mut layer = layer(4);
        let input = inputs(10);
        let analytic = grad_of(&mut layer, &input, Layout::single(10));
        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high = loss(&layer, &bumped, Layout::single(10));
            bumped.data[index] -= 2.0 * epsilon;
            let low = loss(&layer, &bumped, Layout::single(10));
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (analytic.data[index] - numeric).abs() < 2e-2,
                "index {index}: {} vs {numeric}",
                analytic.data[index]
            );
        }
    }

    #[test]
    fn backward_matches_finite_differences_with_padding() {
        let mut layer = layer(3);
        let input = inputs(10);
        let valid = [true, true, true, true, true, true, true, true, false, false];
        let layout = Layout {
            seq_len: Some(5),
            valid: Some(&valid),
        };
        let analytic = grad_of(&mut layer, &input, layout);
        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high = loss(&layer, &bumped, layout);
            bumped.data[index] -= 2.0 * epsilon;
            let low = loss(&layer, &bumped, layout);
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (analytic.data[index] - numeric).abs() < 2e-2,
                "index {index}: {} vs {numeric}",
                analytic.data[index]
            );
        }
    }

    /// Finite differences over one parameter group, picked by `pick`.
    fn check_weights(pick: fn(&mut GatedDeltaNet) -> &mut Param) {
        let mut layer = layer(4);
        let input = inputs(10);
        grad_of(&mut layer, &input, Layout::single(10));
        let analytic = pick(&mut layer).grad.data.clone();
        assert!(analytic.iter().any(|&g| g != 0.0));
        let epsilon = 1e-3;
        for (index, &expected) in analytic.iter().enumerate() {
            let mut probe = layer.clone();
            pick(&mut probe).value.data[index] += epsilon;
            let high = loss(&probe, &input, Layout::single(10));
            pick(&mut probe).value.data[index] -= 2.0 * epsilon;
            let low = loss(&probe, &input, Layout::single(10));
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (expected - numeric).abs() < 2e-2,
                "index {index}: {expected} vs {numeric}"
            );
        }
    }

    #[test]
    fn query_weight_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.query.weight);
    }

    #[test]
    fn key_weight_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.key.weight);
    }

    #[test]
    fn value_weight_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.value.weight);
    }

    #[test]
    fn output_weight_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.output.weight);
    }

    #[test]
    fn decay_weight_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.decay.weight);
    }

    #[test]
    fn write_weight_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.write.weight);
    }

    #[test]
    fn decay_bias_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.decay_bias);
    }

    #[test]
    fn decay_scale_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.decay_scale);
    }

    #[test]
    fn conv_taps_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.conv);
    }

    #[test]
    fn gate_down_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.gate_down.weight);
    }

    #[test]
    fn gate_up_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.gate_up.weight);
    }

    #[test]
    fn output_norm_gradient_matches_finite_differences() {
        check_weights(|l| &mut l.output_norm.weight);
    }

    #[test]
    fn backward_without_a_convolution_matches_finite_differences() {
        let mut cfg = config(4);
        cfg.conv_size = 0;
        let mut layer = GatedDeltaNet::new(&cfg, 12, &mut StdRng::seed_from_u64(4));
        let input = inputs(6);
        let analytic = grad_of(&mut layer, &input, Layout::single(6));
        let epsilon = 1e-3;
        for index in 0..input.data.len() {
            let mut bumped = input.clone();
            bumped.data[index] += epsilon;
            let high = loss(&layer, &bumped, Layout::single(6));
            bumped.data[index] -= 2.0 * epsilon;
            let low = loss(&layer, &bumped, Layout::single(6));
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (analytic.data[index] - numeric).abs() < 2e-2,
                "index {index}"
            );
        }
    }
}
