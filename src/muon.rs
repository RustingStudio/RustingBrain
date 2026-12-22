//! Muon: momentum orthogonalized by a Newton-Schulz iteration.
//!
//! See [`Optimizer::Muon`](crate::optimizers::Optimizer::Muon). Only weights
//! flagged [`Param::hidden_matrix`](crate::param::Param) take this step; the
//! rest take the AdamW half of the optimizer.

use crate::matrix::Matrix;

/// Quintic Newton-Schulz coefficients from Keller Jordan's reference, also
/// used by "Muon is Scalable for LLM Training".
pub(crate) const NS_COEFFICIENTS: (f32, f32, f32) = (3.4445, -4.7750, 2.0315);

/// The nearest semi-orthogonal matrix to `gradient`, approximately: every
/// singular value is pushed into roughly `[0.7, 1.2]` and the singular vectors
/// are kept.
pub fn newton_schulz(gradient: &Matrix, steps: usize) -> Matrix {
    let (a, b, c) = NS_COEFFICIENTS;
    let tall = gradient.rows > gradient.cols;
    let mut x = match tall {
        true => transposed(gradient),
        false => gradient.clone(),
    };
    let norm = x.data.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-7;
    for value in x.data.iter_mut() {
        *value /= norm;
    }
    let n = x.rows;
    let mut gram = Matrix::new(n, n);
    let mut gram2 = Matrix::new(n, n);
    let mut next = Matrix::new(x.rows, x.cols);
    for _ in 0..steps {
        x.dot_rhs_transposed(&x, &mut gram);
        gram.dot(&gram, &mut gram2);
        // gram2 <- b A + c A A
        for (aa, a1) in gram2.data.iter_mut().zip(&gram.data) {
            *aa = b * a1 + c * *aa;
        }
        gram2.dot(&x, &mut next);
        for (n, x) in next.data.iter_mut().zip(&x.data) {
            *n += a * x;
        }
        std::mem::swap(&mut x, &mut next);
    }
    match tall {
        true => transposed(&x),
        false => x,
    }
}

pub(crate) fn transposed(m: &Matrix) -> Matrix {
    let mut out = Matrix::new(m.cols, m.rows);
    for i in 0..m.rows {
        for j in 0..m.cols {
            out.data[j * m.rows + i] = m.data[i * m.cols + j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn gaussian(rows: usize, cols: usize, seed: u64) -> Matrix {
        let mut rng = StdRng::seed_from_u64(seed);
        let data = (0..rows * cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
        Matrix::from_vec(rows, cols, data)
    }

    /// The smaller Gram matrix, whose eigenvalues are the squared singular
    /// values.
    fn gram(x: &Matrix) -> Matrix {
        if x.rows <= x.cols {
            let mut out = Matrix::new(x.rows, x.rows);
            x.dot_rhs_transposed(x, &mut out);
            out
        } else {
            let mut out = Matrix::new(x.cols, x.cols);
            x.dot_self_transposed(x, &mut out);
            out
        }
    }

    fn largest_eigenvalue(m: &Matrix) -> f32 {
        let mut v = vec![1.0f32; m.rows];
        let mut lambda = 0.0;
        for _ in 0..500 {
            let w: Vec<f32> = (0..m.rows)
                .map(|i| m.row(i).iter().zip(&v).map(|(a, b)| a * b).sum())
                .collect();
            let norm = w.iter().map(|x| x * x).sum::<f32>().sqrt();
            lambda = norm / v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v = w.iter().map(|x| x / norm).collect();
        }
        lambda
    }

    /// Extremes of the singular values, by power iteration on the Gram matrix
    /// and on its shift `lambda_max I - Gram`.
    fn singular_value_range(x: &Matrix) -> (f32, f32) {
        let gram = gram(x);
        let top = largest_eigenvalue(&gram);
        let mut shifted = gram.clone();
        for value in shifted.data.iter_mut() {
            *value = -*value;
        }
        for i in 0..gram.rows {
            shifted.data[i * gram.cols + i] += top;
        }
        let bottom = top - largest_eigenvalue(&shifted);
        (bottom.max(0.0).sqrt(), top.sqrt())
    }

    #[test]
    fn newton_schulz_output_has_singular_values_near_one() {
        for (rows, cols) in [(12, 20), (20, 12)] {
            let x = newton_schulz(&gaussian(rows, cols, 7), 5);
            assert_eq!((x.rows, x.cols), (rows, cols));
            let (low, high) = singular_value_range(&x);
            assert!(
                (0.6..=1.2).contains(&low) && (0.6..=1.2).contains(&high),
                "{rows}x{cols}: singular values span [{low}, {high}]"
            );
        }
    }

    #[test]
    fn newton_schulz_keeps_the_singular_vectors() {
        for (rows, cols) in [(12, 20), (20, 12)] {
            let g = gaussian(rows, cols, 11);
            let x = newton_schulz(&g, 5);
            // X = U f(S) V^T and G = U S V^T give X^T G = V f(S) S V^T.
            let mut m = Matrix::new(cols, cols);
            x.dot_self_transposed(&g, &mut m);
            let scale = m.data.iter().fold(0.0f32, |a, b| a.max(b.abs()));
            for i in 0..cols {
                for j in 0..cols {
                    let (a, b) = (m.data[i * cols + j], m.data[j * cols + i]);
                    assert!((a - b).abs() <= 1e-3 * scale, "({i}, {j}): {a} vs {b}");
                }
            }
            let mut rng = StdRng::seed_from_u64(3);
            for _ in 0..20 {
                let v: Vec<f32> = (0..cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
                let quadratic: f32 = (0..cols)
                    .map(|i| v[i] * m.row(i).iter().zip(&v).map(|(a, b)| a * b).sum::<f32>())
                    .sum();
                assert!(quadratic >= -1e-3 * scale, "v^T X^T G v = {quadratic}");
            }
        }
    }

    #[test]
    fn an_orthogonal_input_is_a_fixed_point_up_to_scale() {
        // Four rows of a 6x6 Householder reflection: orthonormal rows.
        let v = [1.0f32, -2.0, 0.5, 3.0, -1.0, 2.0];
        let norm: f32 = v.iter().map(|x| x * x).sum();
        let q: Vec<f32> = (0..4)
            .flat_map(|i| (0..6).map(move |j| (i == j) as u8 as f32 - 2.0 * v[i] * v[j] / norm))
            .collect();
        let q = Matrix::from_vec(4, 6, q);
        let mut input = q.clone();
        for value in input.data.iter_mut() {
            *value *= 3.0;
        }
        let x = newton_schulz(&input, 5);
        let k = x.data.iter().zip(&q.data).map(|(a, b)| a * b).sum::<f32>() / 4.0;
        assert!((0.6..=1.2).contains(&k), "scale {k}");
        for (a, b) in x.data.iter().zip(&q.data) {
            assert!((a - k * b).abs() < 1e-4, "{a} vs {}", k * b);
        }
    }

    fn param(rows: usize, cols: usize, seed: u64, hidden: bool) -> crate::param::Param {
        let mut param = crate::param::Param::new(gaussian(rows, cols, seed));
        param.grad = gaussian(rows, cols, seed + 100);
        param.hidden_matrix = hidden;
        param
    }

    #[test]
    fn muon_moves_matrices_and_adam_moves_the_rest() {
        let optimizer = crate::optimizers::Optimizer::muon(0.02, 0.1);
        let mut matrix = param(6, 10, 1, true);
        let mut other = param(6, 10, 1, false);
        let mut adam = param(6, 10, 1, false);
        let before = matrix.value.clone();
        let grad = matrix.grad.clone();
        matrix.step(&optimizer, 1, 0.5);
        other.step(&optimizer, 1, 0.5);
        adam.step(&optimizer.adam_half(), 1, 0.5);
        assert_eq!(other.value, adam.value, "the rest takes the AdamW half");

        // B = G * scale; Nesterov G' = G + 0.95 B.
        let mut update = grad.clone();
        for value in update.data.iter_mut() {
            *value *= 0.5 * 1.95;
        }
        let x = newton_schulz(&update, 5);
        let shape = 0.2 * 10f32.sqrt();
        for ((w, w0), x) in matrix.value.data.iter().zip(&before.data).zip(&x.data) {
            let expected = w0 - 0.02 * (shape * x + 0.1 * w0);
            assert!((w - expected).abs() < 1e-6, "{w} vs {expected}");
        }
        assert_ne!(matrix.value, adam.value);
        let (momentum, _) = matrix.moments().unwrap();
        for (m, g) in momentum.data.iter().zip(&grad.data) {
            assert!((m - 0.5 * g).abs() < 1e-7);
        }
    }

    #[test]
    fn a_muon_step_has_the_expected_update_norm() {
        let (rows, cols) = (16, 24);
        let mut matrix = param(rows, cols, 5, true);
        let before = matrix.value.clone();
        let lr = 0.01;
        matrix.step(&crate::optimizers::Optimizer::muon(lr, 0.0), 1, 1.0);
        let norm = matrix
            .value
            .data
            .iter()
            .zip(&before.data)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        let expected = lr * 0.2 * (cols as f32).sqrt() * (rows as f32).sqrt();
        assert!(
            (norm / expected - 1.0).abs() < 0.25,
            "update norm {norm}, expected about {expected}"
        );
    }
}
