//! Cellular sheaves of real vector spaces over a 1-dimensional complex.
//!
//! A sheaf `F` assigns a stalk `F(v) = ℝ^{d_v}` to every vertex, a stalk
//! `F(e) = ℝ^{k_e}` to every edge, and to every incidence `v ◁ e` a linear
//! restriction map `F(v) → F(e)`. An assignment `c = (c_v)` of vectors to
//! vertices is **consistent across edge** `e = (t, h)` when both endpoints
//! restrict to the same value on `e`:
//!
//! ```text
//!     F_{h◁e} c_h  =  F_{t◁e} c_t .
//! ```
//!
//! The coboundary `δ : C⁰ → C¹`, `(δc)_e = F_{h◁e} c_h − F_{t◁e} c_t`,
//! collects all these conditions; global sections are `H⁰ = ker δ`, and
//! `H¹ = C¹ / im δ` measures the obstructions to gluing.
//!
//! Essl calls restriction maps *consistency maps*; his maps `s` (tail side)
//! and `r` (head side) are exactly `F_{t◁e}` and `F_{h◁e}` here.

use crate::{Complex, Error, Result, null_space, numerical_rank};
use nalgebra::{DMatrix, DVector};
use std::sync::Arc;

/// One edge's `(tail, head)` restriction maps, shared between edges.
type SharedMaps = (Arc<DMatrix<f64>>, Arc<DMatrix<f64>>);

/// A cellular sheaf on a [`Complex`].
#[derive(Debug, Clone)]
pub struct CellularSheaf {
    complex: Complex,
    vertex_dims: Vec<usize>,
    edge_dims: Vec<usize>,
    // Shared: a time-invariant filter on a million-sample line stores its
    // maps once, and code that walks the edges can tell in O(1) that two
    // edges carry the same maps (`Arc::ptr_eq`).
    tail_maps: Vec<Arc<DMatrix<f64>>>,
    head_maps: Vec<Arc<DMatrix<f64>>>,
}

impl CellularSheaf {
    /// Builds a sheaf from its restriction maps, one `(tail_map, head_map)`
    /// pair per edge, checking every dimension.
    pub fn new(
        complex: Complex,
        vertex_dims: Vec<usize>,
        restrictions: Vec<(DMatrix<f64>, DMatrix<f64>)>,
    ) -> Result<Self> {
        // Consecutive edges with equal maps share one copy.
        let mut shared: Vec<SharedMaps> = Vec::with_capacity(restrictions.len());
        for (tm, hm) in restrictions {
            let t = match shared.last() {
                Some((pt, _)) if **pt == tm => Arc::clone(pt),
                _ => Arc::new(tm),
            };
            let h = match shared.last() {
                Some((_, ph)) if **ph == hm => Arc::clone(ph),
                _ => Arc::new(hm),
            };
            shared.push((t, h));
        }
        Self::from_shared(complex, vertex_dims, shared)
    }

    /// The same restriction maps on every edge, stored once.
    pub fn uniform(
        complex: Complex,
        vertex_dims: Vec<usize>,
        tail: DMatrix<f64>,
        head: DMatrix<f64>,
    ) -> Result<Self> {
        let (t, h) = (Arc::new(tail), Arc::new(head));
        let shared = vec![(t, h); complex.n_edges()];
        Self::from_shared(complex, vertex_dims, shared)
    }

    fn from_shared(
        complex: Complex,
        vertex_dims: Vec<usize>,
        restrictions: Vec<SharedMaps>,
    ) -> Result<Self> {
        if vertex_dims.len() != complex.n_vertices() {
            return Err(Error::Invalid("one stalk dimension per vertex".into()));
        }
        if restrictions.len() != complex.n_edges() {
            return Err(Error::Invalid(
                "one pair of restriction maps per edge".into(),
            ));
        }
        let mut edge_dims = Vec::with_capacity(restrictions.len());
        let mut tail_maps = Vec::with_capacity(restrictions.len());
        let mut head_maps = Vec::with_capacity(restrictions.len());
        for (e, (tm, hm)) in restrictions.into_iter().enumerate() {
            let (t, h) = complex.boundary(e);
            if tm.nrows() != hm.nrows() {
                return Err(Error::Invalid(format!(
                    "edge {e}: both restriction maps must land in the same edge stalk"
                )));
            }
            if tm.ncols() != vertex_dims[t] || hm.ncols() != vertex_dims[h] {
                return Err(Error::Invalid(format!(
                    "edge {e}: restriction maps do not match the vertex stalks"
                )));
            }
            edge_dims.push(tm.nrows());
            tail_maps.push(tm);
            head_maps.push(hm);
        }
        Ok(Self {
            complex,
            vertex_dims,
            edge_dims,
            tail_maps,
            head_maps,
        })
    }

    /// The constant sheaf `ℝ^d` (identity restrictions). Its cohomology is the
    /// ordinary cohomology of the complex, `d` copies of it.
    pub fn constant(complex: Complex, d: usize) -> Self {
        let id = DMatrix::<f64>::identity(d, d);
        let dims = vec![d; complex.n_vertices()];
        Self::uniform(complex, dims, id.clone(), id).expect("constant sheaf is well formed")
    }

    /// The underlying complex.
    pub fn complex(&self) -> &Complex {
        &self.complex
    }

    /// Stalk dimension at each vertex.
    pub fn vertex_dims(&self) -> &[usize] {
        &self.vertex_dims
    }

    /// Stalk dimension at each edge.
    pub fn edge_dims(&self) -> &[usize] {
        &self.edge_dims
    }

    /// Restriction from the tail vertex of `edge` into the edge stalk.
    pub fn tail_map(&self, edge: usize) -> &DMatrix<f64> {
        &self.tail_maps[edge]
    }

    /// Restriction from the head vertex of `edge` into the edge stalk.
    pub fn head_map(&self, edge: usize) -> &DMatrix<f64> {
        &self.head_maps[edge]
    }

    /// Whether two edges carry the very same stored restriction maps
    /// (an O(1) test; equal maps on adjacent edges are always shared).
    pub fn same_maps(&self, e1: usize, e2: usize) -> bool {
        Arc::ptr_eq(&self.tail_maps[e1], &self.tail_maps[e2])
            && Arc::ptr_eq(&self.head_maps[e1], &self.head_maps[e2])
    }

    /// Offset of each vertex stalk inside the stacked cochain vector `C⁰`.
    pub fn vertex_offsets(&self) -> Vec<usize> {
        offsets(&self.vertex_dims)
    }

    /// Offset of each edge stalk inside `C¹`.
    pub fn edge_offsets(&self) -> Vec<usize> {
        offsets(&self.edge_dims)
    }

    /// `dim C⁰`.
    pub fn dim_c0(&self) -> usize {
        self.vertex_dims.iter().sum()
    }

    /// `dim C¹`.
    pub fn dim_c1(&self) -> usize {
        self.edge_dims.iter().sum()
    }

    /// The coboundary matrix `δ : C⁰ → C¹`.
    pub fn coboundary(&self) -> DMatrix<f64> {
        let vo = self.vertex_offsets();
        let eo = self.edge_offsets();
        let mut d = DMatrix::zeros(self.dim_c1(), self.dim_c0());
        for (e, &(t, h)) in self.complex.edges().iter().enumerate() {
            let k = self.edge_dims[e];
            let mut tv = d.view_mut((eo[e], vo[t]), (k, self.vertex_dims[t]));
            tv -= &*self.tail_maps[e];
            let mut hv = d.view_mut((eo[e], vo[h]), (k, self.vertex_dims[h]));
            hv += &*self.head_maps[e];
        }
        d
    }

    /// The sheaf Laplacian `L = δᵀ δ` (Hansen & Ghrist). Its kernel is `H⁰`,
    /// and `cᵀ L c = ‖δ c‖²` is the total squared inconsistency of `c`.
    pub fn laplacian(&self) -> DMatrix<f64> {
        let d = self.coboundary();
        d.transpose() * d
    }

    /// Cohomology dimensions `(dim H⁰, dim H¹)`.
    ///
    /// Their difference is the Euler characteristic `dim C⁰ − dim C¹`, which
    /// depends only on the stalk dimensions, never on the maps.
    pub fn cohomology(&self) -> (usize, usize) {
        let r = numerical_rank(&self.coboundary());
        (self.dim_c0() - r, self.dim_c1() - r)
    }

    /// An orthonormal basis of the global sections `H⁰ = ker δ`, as columns.
    pub fn global_sections(&self) -> DMatrix<f64> {
        null_space(&self.coboundary())
    }

    /// Splits a stacked cochain into per-vertex stalk vectors.
    pub fn split(&self, c: &DVector<f64>) -> Vec<DVector<f64>> {
        let vo = self.vertex_offsets();
        (0..self.vertex_dims.len())
            .map(|v| c.rows(vo[v], self.vertex_dims[v]).into_owned())
            .collect()
    }

    /// Stacks per-vertex stalk vectors into one cochain.
    pub fn stack(&self, stalks: &[DVector<f64>]) -> Result<DVector<f64>> {
        if stalks.len() != self.vertex_dims.len()
            || stalks
                .iter()
                .zip(&self.vertex_dims)
                .any(|(s, &d)| s.len() != d)
        {
            return Err(Error::Invalid(
                "stalk vectors do not match the sheaf".into(),
            ));
        }
        Ok(DVector::from_iterator(
            self.dim_c0(),
            stalks.iter().flat_map(|s| s.iter().copied()),
        ))
    }

    /// Per-edge inconsistency `‖F_{h◁e} c_h − F_{t◁e} c_t‖` of an assignment.
    pub fn edge_discrepancies(&self, c: &DVector<f64>) -> Vec<f64> {
        let dc = self.coboundary() * c;
        let eo = self.edge_offsets();
        (0..self.edge_dims.len())
            .map(|e| dc.rows(eo[e], self.edge_dims[e]).norm())
            .collect()
    }

    /// The largest edge discrepancy: zero exactly for global sections.
    ///
    /// This is the edge-wise version of Robinson's *consistency radius*.
    pub fn consistency_radius(&self, c: &DVector<f64>) -> f64 {
        self.edge_discrepancies(c).into_iter().fold(0.0, f64::max)
    }

    /// The nearest global section to `c` in the Euclidean norm.
    pub fn project_to_sections(&self, c: &DVector<f64>) -> DVector<f64> {
        let k = self.global_sections();
        &k * (k.transpose() * c)
    }
}

fn offsets(dims: &[usize]) -> Vec<usize> {
    let mut acc = 0;
    dims.iter()
        .map(|&d| {
            let o = acc;
            acc += d;
            o
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_sheaf_recovers_betti_numbers() {
        let tri = Complex::new(4, vec![(0, 1), (1, 2), (2, 0), (2, 3)]).unwrap();
        let (b0, b1) = tri.betti();
        for d in 1..4 {
            let s = CellularSheaf::constant(tri.clone(), d);
            assert_eq!(s.cohomology(), (d * b0, d * b1));
        }
    }

    #[test]
    fn twisted_loop_kills_sections() {
        // A Möbius-style twist: going around the loop flips the sign, so the
        // only consistent assignment is zero and H⁰ = 0, H¹ = 0.
        let c = Complex::cycle(3).unwrap();
        let id = DMatrix::identity(1, 1);
        let flip = -DMatrix::identity(1, 1);
        let maps = vec![
            (id.clone(), id.clone()),
            (id.clone(), id.clone()),
            (flip, id),
        ];
        let s = CellularSheaf::new(c, vec![1; 3], maps).unwrap();
        assert_eq!(s.cohomology(), (0, 0));
    }

    #[test]
    fn projection_lands_on_sections() {
        let s = CellularSheaf::constant(Complex::line(5), 2);
        let c = DVector::from_fn(10, |i, _| (i as f64).sin());
        let p = s.project_to_sections(&c);
        assert!(s.consistency_radius(&p) < 1e-12);
        assert!(s.consistency_radius(&c) > 0.1);
    }
}
