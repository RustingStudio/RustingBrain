//! The chunk primitives of Gated DeltaNet and their adjoints.
//!
//! Each forward has a `*_backward` that maps the gradient of its outputs to
//! the gradient of its inputs, and each pair has a finite-difference test.
//! Everything here is FP32 and small (`C x C` or `C x d`), so plain loops.

// Index loops read as the formulas they implement.
#![allow(clippy::needless_range_loop)]

use crate::matrix::Matrix;

/// `(I + diag(beta) N)^-1 rhs` by forward substitution. Only the strict lower
/// triangle of `n` is read.
pub fn unit_lower_solve(n: &Matrix, beta: &[f32], rhs: &Matrix) -> Matrix {
    let mut x = rhs.clone();
    for t in 0..rhs.rows {
        for i in 0..t {
            let factor = beta[t] * n.data[t * n.cols + i];
            if factor != 0.0 {
                for c in 0..rhs.cols {
                    x.data[t * rhs.cols + c] -= factor * x.data[i * rhs.cols + c];
                }
            }
        }
    }
    x
}

/// `(I + diag(beta) N)^-T rhs` by back substitution.
pub fn unit_lower_solve_transpose(n: &Matrix, beta: &[f32], rhs: &Matrix) -> Matrix {
    let mut y = rhs.clone();
    for i in (0..rhs.rows).rev() {
        for t in i + 1..rhs.rows {
            let factor = beta[t] * n.data[t * n.cols + i];
            if factor != 0.0 {
                for c in 0..rhs.cols {
                    y.data[i * rhs.cols + c] -= factor * y.data[t * rhs.cols + c];
                }
            }
        }
    }
    y
}

/// Gradients of [`unit_lower_solve`] given its output `x`: `(dN, dbeta, drhs)`.
/// `dN` is zero on and above the diagonal.
pub fn unit_lower_solve_backward(
    n: &Matrix,
    beta: &[f32],
    x: &Matrix,
    grad_x: &Matrix,
) -> (Matrix, Vec<f32>, Matrix) {
    let grad_rhs = unit_lower_solve_transpose(n, beta, grad_x);
    // dL = -drhs x^T on the strict lower triangle; L = I + diag(beta) N.
    let size = x.rows;
    let mut grad_n = Matrix::new(size, size);
    let mut grad_beta = vec![0.0; size];
    for t in 0..size {
        for i in 0..t {
            let grad_l = -crate::matrix::dot(grad_rhs.row(t), x.row(i));
            grad_n.data[t * size + i] = beta[t] * grad_l;
            grad_beta[t] += n.data[t * n.cols + i] * grad_l;
        }
    }
    (grad_n, grad_beta, grad_rhs)
}

/// Gradients of [`unit_lower_solve_transpose`] given its output `y`.
pub fn unit_lower_solve_transpose_backward(
    n: &Matrix,
    beta: &[f32],
    y: &Matrix,
    grad_y: &Matrix,
) -> (Matrix, Vec<f32>, Matrix) {
    let grad_rhs = unit_lower_solve(n, beta, grad_y);
    // dL^T = -drhs y^T, so dL[t, i] = -y_t . drhs_i.
    let size = y.rows;
    let mut grad_n = Matrix::new(size, size);
    let mut grad_beta = vec![0.0; size];
    for t in 0..size {
        for i in 0..t {
            let grad_l = -crate::matrix::dot(y.row(t), grad_rhs.row(i));
            grad_n.data[t * size + i] = beta[t] * grad_l;
            grad_beta[t] += n.data[t * n.cols + i] * grad_l;
        }
    }
    (grad_n, grad_beta, grad_rhs)
}

/// `gamma_t = exp(c_t)` and `Gamma[t, i] = exp(c_t - c_i)` for `t >= i` (zero
/// above the diagonal), with `c` the running sum of `log_alpha`.
pub fn decay_matrix(log_alpha: &[f32]) -> (Vec<f32>, Matrix) {
    let size = log_alpha.len();
    let cumulative: Vec<f32> = log_alpha
        .iter()
        .scan(0.0f32, |sum, &value| {
            *sum += value;
            Some(*sum)
        })
        .collect();
    let gamma = cumulative.iter().map(|c| c.exp()).collect();
    let mut big = Matrix::new(size, size);
    for t in 0..size {
        for i in 0..=t {
            big.data[t * size + i] = (cumulative[t] - cumulative[i]).exp();
        }
    }
    (gamma, big)
}

/// `dlog_alpha` from the gradients of both outputs of [`decay_matrix`].
pub fn decay_matrix_backward(
    gamma: &[f32],
    big: &Matrix,
    grad_gamma: &[f32],
    grad_big: &Matrix,
) -> Vec<f32> {
    let size = gamma.len();
    let mut grad_c: Vec<f32> = (0..size).map(|t| grad_gamma[t] * gamma[t]).collect();
    for t in 0..size {
        for i in 0..t {
            let term = grad_big.data[t * size + i] * big.data[t * size + i];
            grad_c[t] += term;
            grad_c[i] -= term;
        }
    }
    // c is a running sum, so its adjoint is a reverse running sum.
    let mut grad = vec![0.0; size];
    let mut sum = 0.0;
    for t in (0..size).rev() {
        sum += grad_c[t];
        grad[t] = sum;
    }
    grad
}

/// Depthwise causal convolution: `out_t[c] = sum_j taps[c, j] * in_{t-j}[c]`,
/// rows before a sequence start reading as zero. `taps` is `[channels, size]`.
pub fn depthwise_causal_conv(input: &Matrix, taps: &Matrix, seq_len: usize) -> Matrix {
    let channels = input.cols;
    let mut output = Matrix::new(input.rows, channels);
    for row in 0..input.rows {
        let position = row % seq_len;
        for lag in 0..taps.cols.min(position + 1) {
            let source = input.row(row - lag);
            let target = output.row_mut(row);
            for c in 0..channels {
                target[c] += taps.data[c * taps.cols + lag] * source[c];
            }
        }
    }
    output
}

/// `(dinput, dtaps)` for [`depthwise_causal_conv`].
pub fn depthwise_causal_conv_backward(
    input: &Matrix,
    taps: &Matrix,
    grad_output: &Matrix,
    seq_len: usize,
) -> (Matrix, Matrix) {
    let channels = input.cols;
    let mut grad_input = Matrix::new(input.rows, channels);
    let mut grad_taps = Matrix::new(taps.rows, taps.cols);
    for row in 0..input.rows {
        let position = row % seq_len;
        for lag in 0..taps.cols.min(position + 1) {
            for c in 0..channels {
                let upstream = grad_output.data[row * channels + c];
                grad_input.data[(row - lag) * channels + c] +=
                    taps.data[c * taps.cols + lag] * upstream;
                grad_taps.data[c * taps.cols + lag] +=
                    input.data[(row - lag) * channels + c] * upstream;
            }
        }
    }
    (grad_input, grad_taps)
}

/// Smallest norm a head is divided by, so a zero vector stays zero.
pub const L2_FLOOR: f32 = 1e-6;

/// `x / max(|x|, 1e-6)` per head of `head_dim` columns. Returns the output and
/// the divisor of every (row, head), row-major.
pub fn l2_normalize_heads(input: &Matrix, head_dim: usize) -> (Matrix, Vec<f32>) {
    let mut output = input.clone();
    let norms = output
        .data
        .chunks_mut(head_dim)
        .map(|head| {
            let norm = head.iter().map(|v| v * v).sum::<f32>().sqrt().max(L2_FLOOR);
            for value in head.iter_mut() {
                *value /= norm;
            }
            norm
        })
        .collect();
    (output, norms)
}

/// `dinput` for [`l2_normalize_heads`], from its output and divisors.
pub fn l2_normalize_heads_backward(
    output: &Matrix,
    norms: &[f32],
    grad_output: &Matrix,
    head_dim: usize,
) -> Matrix {
    let mut grad = grad_output.clone();
    for ((head, y), &norm) in grad
        .data
        .chunks_mut(head_dim)
        .zip(output.data.chunks(head_dim))
        .zip(norms)
    {
        // Inside the floor the divisor is a constant.
        let along = if norm > L2_FLOOR {
            crate::matrix::dot(head, y)
        } else {
            0.0
        };
        for (g, &value) in head.iter_mut().zip(y) {
            *g = (*g - value * along) / norm;
        }
    }
    grad
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic values in roughly `-1..1`.
    pub(crate) fn values(count: usize, seed: u32) -> Vec<f32> {
        (0..count)
            .map(|i| (i as f32 * 0.731 + seed as f32 * 1.37).sin() * 0.9)
            .collect()
    }

    fn matrix(rows: usize, cols: usize, seed: u32) -> Matrix {
        Matrix::from_vec(rows, cols, values(rows * cols, seed))
    }

    /// Weighted sum, so the loss distinguishes every output element.
    fn loss(output: &[f32]) -> f32 {
        output
            .iter()
            .zip(values(output.len(), 99))
            .map(|(a, b)| a * b)
            .sum()
    }

    fn weights(len: usize) -> Vec<f32> {
        values(len, 99)
    }

    /// Central-difference check of `analytic` against `forward` over `point`.
    fn check(point: &[f32], analytic: &[f32], forward: impl Fn(&[f32]) -> f32) {
        let epsilon = 1e-3;
        for index in 0..point.len() {
            let mut bumped = point.to_vec();
            bumped[index] += epsilon;
            let high = forward(&bumped);
            bumped[index] -= 2.0 * epsilon;
            let low = forward(&bumped);
            let numeric = (high - low) / (2.0 * epsilon);
            assert!(
                (analytic[index] - numeric).abs() < 2e-2,
                "index {index}: {} vs {numeric}",
                analytic[index]
            );
        }
    }

    const SIZE: usize = 5;

    fn solve_inputs() -> (Matrix, Vec<f32>, Matrix) {
        let mut n = matrix(SIZE, SIZE, 1);
        for value in &mut n.data {
            *value *= 0.5;
        }
        let beta: Vec<f32> = values(SIZE, 2).iter().map(|v| 0.5 + 0.4 * v).collect();
        (n, beta, matrix(SIZE, 3, 3))
    }

    #[test]
    fn unit_lower_solve_inverts_the_triangle() {
        let (n, beta, rhs) = solve_inputs();
        let x = unit_lower_solve(&n, &beta, &rhs);
        for t in 0..SIZE {
            for c in 0..3 {
                let mut value = x.data[t * 3 + c];
                for i in 0..t {
                    value += beta[t] * n.data[t * SIZE + i] * x.data[i * 3 + c];
                }
                assert!((value - rhs.data[t * 3 + c]).abs() < 1e-5);
            }
        }
        let y = unit_lower_solve_transpose(&n, &beta, &rhs);
        for i in 0..SIZE {
            for c in 0..3 {
                let mut value = y.data[i * 3 + c];
                for t in i + 1..SIZE {
                    value += n.data[t * SIZE + i] * beta[t] * y.data[t * 3 + c];
                }
                assert!((value - rhs.data[i * 3 + c]).abs() < 1e-5);
            }
        }
    }

    fn solve_grads(transpose: bool) -> (Matrix, Vec<f32>, Matrix) {
        let (n, beta, rhs) = solve_inputs();
        let out = if transpose {
            unit_lower_solve_transpose(&n, &beta, &rhs)
        } else {
            unit_lower_solve(&n, &beta, &rhs)
        };
        let grad_out = Matrix::from_vec(out.rows, out.cols, weights(out.data.len()));
        if transpose {
            unit_lower_solve_transpose_backward(&n, &beta, &out, &grad_out)
        } else {
            unit_lower_solve_backward(&n, &beta, &out, &grad_out)
        }
    }

    fn solve_loss(transpose: bool, n: &Matrix, beta: &[f32], rhs: &Matrix) -> f32 {
        let out = if transpose {
            unit_lower_solve_transpose(n, beta, rhs)
        } else {
            unit_lower_solve(n, beta, rhs)
        };
        loss(&out.data)
    }

    #[test]
    fn unit_lower_solve_backward_matches_finite_differences_in_rhs() {
        for transpose in [false, true] {
            let (n, beta, rhs) = solve_inputs();
            let (_, _, grad_rhs) = solve_grads(transpose);
            check(&rhs.data, &grad_rhs.data, |p| {
                solve_loss(transpose, &n, &beta, &Matrix::from_vec(SIZE, 3, p.to_vec()))
            });
        }
    }

    #[test]
    fn unit_lower_solve_backward_matches_finite_differences_in_n() {
        for transpose in [false, true] {
            let (n, beta, rhs) = solve_inputs();
            let (grad_n, _, _) = solve_grads(transpose);
            check(&n.data, &grad_n.data, |p| {
                solve_loss(
                    transpose,
                    &Matrix::from_vec(SIZE, SIZE, p.to_vec()),
                    &beta,
                    &rhs,
                )
            });
        }
    }

    #[test]
    fn unit_lower_solve_backward_matches_finite_differences_in_beta() {
        for transpose in [false, true] {
            let (n, beta, rhs) = solve_inputs();
            let (_, grad_beta, _) = solve_grads(transpose);
            check(&beta, &grad_beta, |p| solve_loss(transpose, &n, p, &rhs));
        }
    }

    fn decay_loss(log_alpha: &[f32]) -> f32 {
        let (gamma, big) = decay_matrix(log_alpha);
        loss(&gamma) + loss(&big.data.iter().map(|v| v * 0.7).collect::<Vec<_>>())
    }

    #[test]
    fn decay_matrix_backward_matches_finite_differences() {
        let log_alpha: Vec<f32> = values(SIZE, 4).iter().map(|v| -0.3 + 0.2 * v).collect();
        let (gamma, big) = decay_matrix(&log_alpha);
        let grad_gamma = weights(SIZE);
        let grad_big = Matrix::from_vec(
            SIZE,
            SIZE,
            weights(SIZE * SIZE).iter().map(|v| v * 0.7).collect(),
        );
        let analytic = decay_matrix_backward(&gamma, &big, &grad_gamma, &grad_big);
        check(&log_alpha, &analytic, decay_loss);
    }

    #[test]
    fn depthwise_causal_conv_backward_matches_finite_differences() {
        // Two sequences of 4, so the sequence boundary is crossed.
        let input = matrix(8, 3, 5);
        let taps = matrix(3, 3, 6);
        let output = depthwise_causal_conv(&input, &taps, 4);
        let grad_out = Matrix::from_vec(8, 3, weights(output.data.len()));
        let (grad_input, grad_taps) = depthwise_causal_conv_backward(&input, &taps, &grad_out, 4);
        check(&input.data, &grad_input.data, |p| {
            loss(&depthwise_causal_conv(&Matrix::from_vec(8, 3, p.to_vec()), &taps, 4).data)
        });
        check(&taps.data, &grad_taps.data, |p| {
            loss(&depthwise_causal_conv(&input, &Matrix::from_vec(3, 3, p.to_vec()), 4).data)
        });
    }

    #[test]
    fn a_causal_conv_does_not_read_across_sequences() {
        let input = matrix(8, 2, 7);
        let taps = matrix(2, 4, 8);
        let both = depthwise_causal_conv(&input, &taps, 4);
        let second =
            depthwise_causal_conv(&Matrix::from_vec(4, 2, input.data[8..].to_vec()), &taps, 4);
        assert_eq!(&both.data[8..], &second.data[..]);
    }

    #[test]
    fn l2_normalize_backward_matches_finite_differences() {
        let input = matrix(3, 6, 9);
        let (output, norms) = l2_normalize_heads(&input, 3);
        let grad_out = Matrix::from_vec(3, 6, weights(18));
        let analytic = l2_normalize_heads_backward(&output, &norms, &grad_out, 3);
        check(&input.data, &analytic.data, |p| {
            loss(
                &l2_normalize_heads(&Matrix::from_vec(3, 6, p.to_vec()), 3)
                    .0
                    .data,
            )
        });
    }
}
