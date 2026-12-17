//! Sparse matrices and a preconditioned conjugate-gradient solver, for sheaf
//! Laplacians on large graphs (a sensor network over time has thousands of
//! vertices; its Laplacian has a few dozen nonzeros per row).

use crate::{Error, Result};
use nalgebra::{DMatrix, DVector};

/// A sparse matrix in compressed sparse row form.
#[derive(Debug, Clone)]
pub struct Csr {
    n_rows: usize,
    n_cols: usize,
    row_start: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl Csr {
    /// Builds a matrix from `(row, col, value)` triplets; duplicates are summed.
    pub fn from_triplets(n_rows: usize, n_cols: usize, mut t: Vec<(usize, usize, f64)>) -> Self {
        t.retain(|&(r, c, v)| r < n_rows && c < n_cols && v != 0.0);
        t.sort_unstable_by_key(|&(r, c, _)| (r, c));
        let mut row_start = vec![0; n_rows + 1];
        let mut cols = Vec::with_capacity(t.len());
        let mut vals: Vec<f64> = Vec::with_capacity(t.len());
        let mut last: Option<(usize, usize)> = None;
        for (r, c, v) in t {
            if last == Some((r, c)) {
                *vals.last_mut().expect("non-empty") += v;
            } else {
                cols.push(c);
                vals.push(v);
                row_start[r + 1] += 1;
                last = Some((r, c));
            }
        }
        for r in 0..n_rows {
            row_start[r + 1] += row_start[r];
        }
        Self {
            n_rows,
            n_cols,
            row_start,
            cols,
            vals,
        }
    }

    /// `(rows, cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.n_rows, self.n_cols)
    }

    /// Number of stored nonzeros.
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// `y = A x`.
    pub fn mul(&self, x: &[f64], y: &mut [f64]) {
        for (r, out) in y.iter_mut().enumerate().take(self.n_rows) {
            let (a, b) = (self.row_start[r], self.row_start[r + 1]);
            *out = self.cols[a..b]
                .iter()
                .zip(&self.vals[a..b])
                .map(|(&c, &v)| v * x[c])
                .sum();
        }
    }

    /// The entry at `(r, c)` (zero if not stored).
    pub fn get(&self, r: usize, c: usize) -> f64 {
        let (a, b) = (self.row_start[r], self.row_start[r + 1]);
        self.cols[a..b]
            .binary_search(&c)
            .map_or(0.0, |k| self.vals[a + k])
    }

    /// The dense copy (for tests and small problems).
    pub fn to_dense(&self) -> DMatrix<f64> {
        let mut m = DMatrix::zeros(self.n_rows, self.n_cols);
        for r in 0..self.n_rows {
            for k in self.row_start[r]..self.row_start[r + 1] {
                m[(r, self.cols[k])] = self.vals[k];
            }
        }
        m
    }
}

/// Outcome of an iterative solve.
#[derive(Debug, Clone)]
pub struct CgSolution {
    /// The solution.
    pub x: DVector<f64>,
    /// Iterations used.
    pub iterations: usize,
    /// Final relative residual `‖b − A x‖ / ‖b‖`.
    pub relative_residual: f64,
}

/// Solves the symmetric positive definite system `A x = b` by conjugate
/// gradients, preconditioned by the inverses of the diagonal blocks given by
/// `blocks` (start index and size of each block, e.g. one per vertex stalk).
///
/// Each iteration needs one product with `A`, which for a sheaf Laplacian
/// only combines a vertex with its neighbours, plus two global sums.
pub fn block_pcg(
    a: &Csr,
    b: &DVector<f64>,
    blocks: &[(usize, usize)],
    tol: f64,
    max_iter: usize,
) -> Result<CgSolution> {
    let n = b.len();
    if a.shape() != (n, n) {
        return Err(Error::Invalid(
            "matrix and right-hand side do not match".into(),
        ));
    }
    // block-Jacobi preconditioner
    let mut inv = Vec::with_capacity(blocks.len());
    for &(s, k) in blocks {
        let d = DMatrix::from_fn(k, k, |i, j| a.get(s + i, s + j));
        let di = d.try_inverse().ok_or_else(|| {
            Error::Singular(format!(
                "diagonal block at {s} is singular: a vertex is unconstrained"
            ))
        })?;
        inv.push((s, k, di));
    }
    let precond = |r: &DVector<f64>, z: &mut DVector<f64>| {
        for (s, k, di) in &inv {
            let zr = di * r.rows(*s, *k);
            z.rows_mut(*s, *k).copy_from(&zr);
        }
    };
    pcg(a, b, &precond, tol, max_iter)
}

/// Like [`block_pcg`], preconditioned instead by exact solves along
/// **chains** of blocks: `chains[k]` lists, in order, the block indices
/// (blocks of size `block`) of one chain, e.g. one sensor's state over time.
/// The preconditioner keeps each chain's block-tridiagonal part of `A` and
/// solves it exactly (block Thomas algorithm, `O(length · block³)`), so the
/// iterations only have to resolve the coupling *between* chains.
pub fn chain_pcg(
    a: &Csr,
    b: &DVector<f64>,
    chains: &[Vec<usize>],
    block: usize,
    tol: f64,
    max_iter: usize,
) -> Result<CgSolution> {
    let n = b.len();
    if a.shape() != (n, n) || chains.iter().flatten().any(|&v| (v + 1) * block > n) {
        return Err(Error::Invalid("chains do not match the matrix".into()));
    }
    let blk = |r: usize, c: usize| {
        DMatrix::from_fn(block, block, |i, j| a.get(r * block + i, c * block + j))
    };
    // per chain: M_i = L_{i-1} S_{i-1}⁻¹ and S_i⁻¹, where S_i is the Schur
    // complement D_i − L_{i−1} S_{i−1}⁻¹ L_{i−1}ᵀ and L_{i−1} = A[i, i−1]
    struct Chain {
        ids: Vec<usize>,
        m: Vec<DMatrix<f64>>,
        s_inv: Vec<DMatrix<f64>>,
        up: Vec<DMatrix<f64>>, // A[i, i+1]
    }
    let mut factored = Vec::with_capacity(chains.len());
    for ids in chains {
        let mut m = Vec::with_capacity(ids.len());
        let mut s_inv: Vec<DMatrix<f64>> = Vec::with_capacity(ids.len());
        let mut up = Vec::with_capacity(ids.len());
        for (i, &v) in ids.iter().enumerate() {
            let mut d = blk(v, v);
            if i > 0 {
                let l = blk(v, ids[i - 1]);
                let mi = &l * &s_inv[i - 1];
                d -= &mi * l.transpose();
                m.push(mi);
            } else {
                m.push(DMatrix::zeros(block, block));
            }
            up.push(
                ids.get(i + 1)
                    .map_or_else(|| DMatrix::zeros(block, block), |&w| blk(v, w)),
            );
            s_inv.push(d.try_inverse().ok_or_else(|| {
                Error::Singular(format!(
                    "chain block {v} is singular: a vertex is unconstrained"
                ))
            })?);
        }
        factored.push(Chain {
            ids: ids.clone(),
            m,
            s_inv,
            up,
        });
    }
    let precond = |r: &DVector<f64>, z: &mut DVector<f64>| {
        for ch in &factored {
            let k = ch.ids.len();
            let mut y: Vec<DVector<f64>> = Vec::with_capacity(k);
            for (i, &v) in ch.ids.iter().enumerate() {
                let mut yi = r.rows(v * block, block).into_owned();
                if i > 0 {
                    yi -= &ch.m[i] * &y[i - 1];
                }
                y.push(yi);
            }
            let mut next: Option<DVector<f64>> = None;
            for i in (0..k).rev() {
                let mut rhs = y[i].clone();
                if let Some(xn) = &next {
                    rhs -= &ch.up[i] * xn;
                }
                let xi = &ch.s_inv[i] * rhs;
                z.rows_mut(ch.ids[i] * block, block).copy_from(&xi);
                next = Some(xi);
            }
        }
    };
    pcg(a, b, &precond, tol, max_iter)
}

/// The diagonal blocks of `A⁻¹` for a block-tridiagonal SPD matrix given as
/// one chain of blocks (selected inversion, `O(length · block³)`).
///
/// For the normal matrix of a weighted least-squares section these blocks
/// are the **posterior covariances** of the stalks: the uncertainty of the
/// estimate at each vertex. With `S_i` the forward Schur complements and
/// `L_i = A[i+1, i]`: `Σ_last = S_last⁻¹`,
/// `Σ_i = S_i⁻¹ + S_i⁻¹ L_iᵀ Σ_{i+1} L_i S_i⁻¹`.
pub fn chain_selected_inverse(a: &Csr, ids: &[usize], block: usize) -> Result<Vec<DMatrix<f64>>> {
    let blk = |r: usize, c: usize| {
        DMatrix::from_fn(block, block, |i, j| a.get(r * block + i, c * block + j))
    };
    let mut s_inv: Vec<DMatrix<f64>> = Vec::with_capacity(ids.len());
    for (i, &v) in ids.iter().enumerate() {
        let mut d = blk(v, v);
        if i > 0 {
            let l = blk(v, ids[i - 1]);
            d -= &l * &s_inv[i - 1] * l.transpose();
        }
        s_inv.push(
            d.try_inverse()
                .ok_or_else(|| Error::Singular(format!("chain block {v} is singular")))?,
        );
    }
    let k = ids.len();
    let mut sigma = vec![DMatrix::zeros(block, block); k];
    if k == 0 {
        return Ok(sigma);
    }
    sigma[k - 1] = s_inv[k - 1].clone();
    for i in (0..k - 1).rev() {
        let l = blk(ids[i + 1], ids[i]);
        let g = &l * &s_inv[i];
        sigma[i] = &s_inv[i] + g.transpose() * &sigma[i + 1] * &g;
    }
    Ok(sigma)
}

/// Preconditioned conjugate gradients with any symmetric positive definite
/// preconditioner `precond(r, z)`: `z = M⁻¹ r`.
pub fn pcg(
    a: &Csr,
    b: &DVector<f64>,
    precond: &dyn Fn(&DVector<f64>, &mut DVector<f64>),
    tol: f64,
    max_iter: usize,
) -> Result<CgSolution> {
    let n = b.len();
    let bn = b.norm().max(f64::MIN_POSITIVE);
    let mut x = DVector::zeros(n);
    let mut r = b.clone();
    let mut z = DVector::zeros(n);
    precond(&r, &mut z);
    let mut p = z.clone();
    let mut rz = r.dot(&z);
    let mut ap = DVector::zeros(n);
    for it in 0..max_iter {
        if r.norm() / bn <= tol {
            return Ok(CgSolution {
                x,
                iterations: it,
                relative_residual: r.norm() / bn,
            });
        }
        a.mul(p.as_slice(), ap.as_mut_slice());
        let pap = p.dot(&ap);
        if pap <= 0.0 {
            return Err(Error::Singular("matrix is not positive definite".into()));
        }
        let alpha = rz / pap;
        x.axpy(alpha, &p, 1.0);
        r.axpy(-alpha, &ap, 1.0);
        precond(&r, &mut z);
        let rz_new = r.dot(&z);
        p = &z + &p * (rz_new / rz);
        rz = rz_new;
    }
    let rel = r.norm() / bn;
    if rel <= tol * 10.0 {
        Ok(CgSolution {
            x,
            iterations: max_iter,
            relative_residual: rel,
        })
    } else {
        Err(Error::Singular(format!(
            "conjugate gradients did not converge ({rel:.1e} after {max_iter} iterations)"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csr_sums_duplicates_and_multiplies() {
        let a = Csr::from_triplets(
            2,
            3,
            vec![(0, 0, 1.0), (1, 2, 2.0), (0, 0, 3.0), (1, 0, -1.0)],
        );
        assert_eq!(a.nnz(), 3);
        let mut y = [0.0; 2];
        a.mul(&[1.0, 5.0, 2.0], &mut y);
        assert_eq!(y, [4.0, 3.0]);
        assert_eq!(a.get(1, 2), 2.0);
    }

    #[test]
    fn pcg_solves_a_laplacian_plus_identity() {
        // path-graph Laplacian + I, in blocks of 2
        let n = 50;
        let mut t = Vec::new();
        for i in 0..n {
            t.push((i, i, 1.0));
            if i + 1 < n {
                t.extend([
                    (i, i, 1.0),
                    (i + 1, i + 1, 1.0),
                    (i, i + 1, -1.0),
                    (i + 1, i, -1.0),
                ]);
            }
        }
        let a = Csr::from_triplets(n, n, t);
        let b = DVector::from_fn(n, |i, _| (i as f64).sin());
        let blocks: Vec<(usize, usize)> = (0..n / 2).map(|k| (2 * k, 2)).collect();
        let s = block_pcg(&a, &b, &blocks, 1e-12, 500).unwrap();
        let exact = a.to_dense().lu().solve(&b).unwrap();
        assert!((&s.x - &exact).amax() < 1e-9);
        // one chain covering everything: the preconditioner is exact
        let chain = vec![(0..n / 2).collect::<Vec<_>>()];
        let c = chain_pcg(&a, &b, &chain, 2, 1e-12, 500).unwrap();
        assert!(
            (&c.x - &exact).amax() < 1e-9 && c.iterations <= 2,
            "{}",
            c.iterations
        );
    }
}
