//! Singular value decomposition by one-sided Jacobi rotations (Hestenes).
//!
//! Why not `nalgebra`'s SVD? On some small, well-conditioned matrices that
//! arise here (coboundaries stacked with input constraints) `nalgebra` 0.35
//! returned factors whose product missed the input by ~1e-4, enough to break
//! exact section solves (see the `nalgebra_regression` test). One-sided
//! Jacobi is simple, works for any shape, and computes small singular
//! values to high *relative* accuracy, which is exactly what rank and
//! null-space decisions need.
//!
//! The method orthogonalises the columns of `W = A` pairwise with plane
//! rotations, accumulating them in `V`, until all column pairs are
//! orthogonal to working precision. Then `A V = W`, the singular values are
//! the column norms of `W`, and `U = W Σ⁻¹`.

use nalgebra::{DMatrix, DVector};

/// A full SVD `A = U diag(s) Vᵀ` of an `m × n` matrix, with `s` sorted
/// in decreasing order. `V` is `n × n` orthogonal; `U` is `m × n` and its
/// columns for zero singular values are zero.
#[derive(Debug, Clone)]
pub struct Svd {
    /// Left singular vectors, `m × n`.
    pub u: DMatrix<f64>,
    /// Singular values, length `n`, decreasing.
    pub s: DVector<f64>,
    /// Right singular vectors, `n × n`.
    pub v: DMatrix<f64>,
}

impl Svd {
    /// Computes the decomposition.
    pub fn new(a: &DMatrix<f64>) -> Self {
        let (m, n) = a.shape();
        let mut w = a.clone();
        let mut v = DMatrix::<f64>::identity(n, n);
        let tol = f64::EPSILON * 4.0;
        for _sweep in 0..80 {
            let mut rotated = false;
            // squared column norms, refreshed every sweep and updated in
            // closed form after each rotation (saves two of three dot products)
            let mut nrm: Vec<f64> = (0..n).map(|k| w.column(k).norm_squared()).collect();
            for p in 0..n {
                for q in p + 1..n {
                    let (alpha, beta) = (nrm[p], nrm[q]);
                    let gamma = w.column(p).dot(&w.column(q));
                    if gamma == 0.0 || gamma.abs() <= tol * (alpha * beta).sqrt() {
                        continue;
                    }
                    rotated = true;
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = c * t;
                    rotate(&mut w, m, p, q, c, s);
                    rotate(&mut v, n, p, q, c, s);
                    nrm[p] = (alpha - t * gamma).max(0.0);
                    nrm[q] = (beta + t * gamma).max(0.0);
                }
            }
            if !rotated {
                break;
            }
        }
        let norms: Vec<f64> = (0..n).map(|k| w.column(k).norm()).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
        let mut u = DMatrix::zeros(m, n);
        let mut vs = DMatrix::zeros(n, n);
        let mut s = DVector::zeros(n);
        for (k, &j) in order.iter().enumerate() {
            s[k] = norms[j];
            vs.set_column(k, &v.column(j));
            if norms[j] > 0.0 {
                u.set_column(k, &(w.column(j) / norms[j]));
            }
        }
        Self { u, s, v: vs }
    }

    /// Default rank tolerance `16 · max(m, n) · ε · σ_max`.
    pub fn default_tol(&self) -> f64 {
        16.0 * (self.u.nrows().max(self.v.nrows()) as f64) * f64::EPSILON * self.s.max()
    }

    /// Number of singular values above `tol`.
    pub fn rank(&self, tol: f64) -> usize {
        self.s.iter().filter(|&&x| x > tol).count()
    }

    /// Columns of `V` whose singular value is at most `tol`: an orthonormal
    /// basis of the null space.
    pub fn null_space(&self, tol: f64) -> DMatrix<f64> {
        let r = self.rank(tol);
        self.v.columns(r, self.v.ncols() - r).into_owned()
    }

    /// Minimum-norm least-squares solution of `A x = b`, treating singular
    /// values at or below `tol` as zero (the pseudo-inverse).
    pub fn solve(&self, b: &DVector<f64>, tol: f64) -> DVector<f64> {
        let r = self.rank(tol);
        let mut coeff = self.u.columns(0, r).transpose() * b;
        for k in 0..r {
            coeff[k] /= self.s[k];
        }
        self.v.columns(0, r) * coeff
    }
}

/// Rotates columns `p < q` in place (storage is column-major, so each
/// column is a contiguous slice).
fn rotate(m: &mut DMatrix<f64>, rows: usize, p: usize, q: usize, c: f64, s: f64) {
    let data = m.as_mut_slice();
    let (left, right) = data.split_at_mut(q * rows);
    let cp = &mut left[p * rows..(p + 1) * rows];
    let cq = &mut right[..rows];
    for (a, b) in cp.iter_mut().zip(cq.iter_mut()) {
        let (x, y) = (*a, *b);
        *a = c * x - s * y;
        *b = s * x + c * y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prng::SplitMix64;

    fn check(a: &DMatrix<f64>) {
        let svd = Svd::new(a);
        let rec = &svd.u * DMatrix::from_diagonal(&svd.s) * svd.v.transpose();
        let scale = 1.0 + a.norm();
        assert!((rec - a).norm() < 1e-13 * scale, "reconstruction");
        let n = a.ncols();
        assert!((svd.v.transpose() * &svd.v - DMatrix::<f64>::identity(n, n)).norm() < 1e-13);
        for k in 1..n {
            assert!(svd.s[k - 1] >= svd.s[k]);
        }
    }

    #[test]
    fn random_shapes() {
        let mut rng = SplitMix64::new(7);
        for &(m, n) in &[(1, 1), (5, 3), (3, 5), (12, 12), (30, 17), (17, 30)] {
            let a = DMatrix::from_fn(m, n, |_, _| rng.gaussian());
            check(&a);
        }
    }

    #[test]
    fn rank_deficient() {
        let mut rng = SplitMix64::new(3);
        let l = DMatrix::from_fn(9, 3, |_, _| rng.gaussian());
        let r = DMatrix::from_fn(3, 7, |_, _| rng.gaussian());
        let a = l * r;
        let svd = Svd::new(&a);
        assert_eq!(svd.rank(svd.default_tol()), 3);
        let k = svd.null_space(svd.default_tol());
        assert_eq!(k.ncols(), 4);
        assert!((&a * k).norm() < 1e-12);
    }

    /// The 18 × 18 system on which `nalgebra` 0.35's SVD lost accuracy.
    #[test]
    fn nalgebra_regression() {
        let a1 = -0.06733817601113573f64;
        let (t, d) = (9usize, 2usize);
        let rows = (t - 1) + t + 1;
        let mut m = DMatrix::<f64>::zeros(rows, t * d);
        for e in 0..t - 1 {
            m[(e, e * d)] = a1;
            m[(e, e * d + 1)] = -1.0;
            m[(e, (e + 1) * d)] = 1.0;
        }
        for v in 0..t {
            m[(t - 1 + v, v * d + 1)] = 1.0;
        }
        m[(rows - 1, 0)] = 1.0;
        check(&m);
        let ours = Svd::new(&m);
        let theirs = m.clone().svd(true, true);
        let rec = theirs.u.unwrap()
            * DMatrix::from_diagonal(&theirs.singular_values)
            * theirs.v_t.unwrap();
        // document the upstream behaviour without failing if it gets fixed
        eprintln!("nalgebra reconstruction error: {:e}", (rec - &m).norm());
        let b = DVector::from_fn(rows, |i, _| (i as f64).cos());
        let x = ours.solve(&b, ours.default_tol());
        assert!((&m * x - b).norm() < 1e-12);
    }
}
