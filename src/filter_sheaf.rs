//! Topological filters: a state sheaf plus input and output maps,
//! Robinson's diagram `S_i ←i— S_s —o→ S_o` (Essl, eq. 1).
//!
//! Every vertex carries a state stalk; `i` reads the input sample out of it
//! and `o` computes the output sample from it. A trajectory of the filter is a
//! global section of the state sheaf. Three constructions are provided:
//!
//! * [`TopologicalFilter::robinson_fir`]: Robinson's FIR sheaf (Essl eqs. 3–6).
//! * [`TopologicalFilter::essl_iir`]: Essl's pole-zero IIR sheaf (eqs. 16–19),
//!   with the output map either as printed or corrected (see [`PaperOutputMap`]).
//! * [`TopologicalFilter::from_state_space`]: the general construction from any
//!   realization `(A, B, C, D)`, possibly different on every edge.

use crate::linalg::Svd;
use crate::{CellularSheaf, Complex, Error, Lti, Result, StateSpace};
use nalgebra::{DMatrix, DVector};
use std::sync::Arc;

/// Which output map `o` to use in Essl's IIR construction.
///
/// The paper's eq. (19) is identical to its FIR output map (6): it applies
/// the feed-forward weights to the stored internal signal but multiplies `b₀`
/// by the raw input `x` instead of the new internal sample
/// `w = x − Σ a_j x_{N−j}`. Likewise eq. (14) for the all-pole case outputs
/// `x_{N−1} + x` rather than `w`. Both disagree with the paper's own filter
/// equations (7) and (15) whenever the feedback is non-trivial. The
/// corrected map is `o = b₀ (x − Σ a_j x_{N−j}) + Σ b_i x_{N−i}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaperOutputMap {
    /// `o = b₀ w + Σ b_i x_{N−i}` with `w` the new internal sample (direct form II).
    Corrected,
    /// Eq. (19) exactly as printed: `o = b₀ x + Σ b_i x_{N−i}`.
    AsPrintedEq19,
    /// Eq. (14) exactly as printed (all-pole case): `o = x_{N−1} + x`.
    AsPrintedEq14,
}

/// A topological filter over a 1-dimensional complex.
#[derive(Debug, Clone)]
pub struct TopologicalFilter {
    sheaf: CellularSheaf,
    // Shared like the sheaf's restriction maps: equal maps on consecutive
    // vertices are stored once.
    input_maps: Vec<Arc<DVector<f64>>>,
    output_maps: Vec<Arc<DVector<f64>>>,
}

/// Shares equal consecutive entries.
fn share(maps: Vec<DVector<f64>>) -> Vec<Arc<DVector<f64>>> {
    let mut out: Vec<Arc<DVector<f64>>> = Vec::with_capacity(maps.len());
    for m in maps {
        let a = match out.last() {
            Some(p) if **p == m => Arc::clone(p),
            _ => Arc::new(m),
        };
        out.push(a);
    }
    out
}

/// How one edge extends a section: `c_head = P c_tail + g u_head`, with
/// `[P | g] = [F_{h◁e}; i]⁻¹ [F_{t◁e} 0; 0 1]`. Computed once per distinct
/// set of maps from the restriction maps themselves; `P` is kept sparse
/// (row-wise) because state-space and cascade realizations are mostly zeros.
struct EdgeStep {
    rows: Vec<Vec<(usize, f64)>>,
    g: Vec<f64>,
}

impl EdgeStep {
    fn new(
        head: &DMatrix<f64>,
        input: &DVector<f64>,
        tail: Option<&DMatrix<f64>>,
        v: usize,
    ) -> Result<Self> {
        let d = input.len();
        if head.nrows() + 1 != d || head.ncols() != d {
            return Err(Error::Invalid(format!(
                "vertex {v}: stalk cannot be determined edge-wise"
            )));
        }
        let mut m = DMatrix::zeros(d, d);
        m.view_mut((0, 0), (d - 1, d)).copy_from(head);
        m.set_row(d - 1, &input.transpose());
        let lu = m.lu();
        let inv = lu
            .try_inverse()
            .filter(|k| k.iter().all(|x| x.is_finite()))
            .ok_or_else(|| Error::Singular(format!("vertex {v}: stalk not determined")))?;
        let g = inv.column(d - 1).iter().copied().collect();
        let rows = match tail {
            Some(t) => {
                let p = inv.columns(0, d - 1) * t;
                (0..p.nrows())
                    .map(|r| {
                        (0..p.ncols())
                            .filter(|&j| p[(r, j)] != 0.0)
                            .map(|j| (j, p[(r, j)]))
                            .collect()
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        Ok(Self { rows, g })
    }
}

/// Result of solving for a global section under constraints.
#[derive(Debug, Clone)]
pub struct GlobalSolve {
    /// The (minimum-norm) section that was found, stacked over all vertices.
    pub cochain: DVector<f64>,
    /// Output sample at every vertex.
    pub outputs: Vec<f64>,
    /// Dimension of the space of sections satisfying the constraints:
    /// zero means the answer is unique.
    pub nullity: usize,
    /// Norm of the constraint residual: (numerically) zero means a section
    /// satisfying every constraint exists.
    pub residual: f64,
}

impl TopologicalFilter {
    /// Assembles a filter from a sheaf and per-vertex input/output maps
    /// (each a row vector on the vertex stalk, stored as a column).
    pub fn new(
        sheaf: CellularSheaf,
        input_maps: Vec<DVector<f64>>,
        output_maps: Vec<DVector<f64>>,
    ) -> Result<Self> {
        let dims = sheaf.vertex_dims();
        if input_maps.len() != dims.len() || output_maps.len() != dims.len() {
            return Err(Error::Invalid(
                "one input and one output map per vertex".into(),
            ));
        }
        for v in 0..dims.len() {
            if input_maps[v].len() != dims[v] || output_maps[v].len() != dims[v] {
                return Err(Error::Invalid(format!("vertex {v}: map size mismatch")));
            }
        }
        Ok(Self {
            sheaf,
            input_maps: share(input_maps),
            output_maps: share(output_maps),
        })
    }

    /// Robinson's FIR filter sheaf on a line of `len` samples (Essl eqs. 3–6).
    ///
    /// Stalk `ℝ^{N+1}` holds the input window `(x₀, …, x_{N−1}, x)`.
    /// Tail map `s` drops the oldest entry, head map `r` drops the newest,
    /// `i` reads `x`, and `o = b₀ x + Σ b_i x_{N−i}`.
    pub fn robinson_fir(b: &[f64], len: usize) -> Result<Self> {
        let n = b
            .len()
            .checked_sub(1)
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::Invalid("an FIR sheaf needs at least two taps".into()))?;
        let s = DMatrix::from_fn(n, n + 1, |r, c| if c == r + 1 { 1.0 } else { 0.0 });
        let r = DMatrix::from_fn(n, n + 1, |r, c| if c == r { 1.0 } else { 0.0 });
        let i = unit(n + 1, n);
        let o = DVector::from_fn(n + 1, |k, _| if k == n { b[0] } else { b[n - k] });
        Self::on_line(len, n + 1, s, r, i, o)
    }

    /// Essl's pole-zero IIR filter sheaf on a line of `len` samples
    /// (eqs. 16–19), with the chosen output map.
    ///
    /// Stalk `ℝ^{N+1}` holds `(x₀, …, x_{N−1}, x)`: the last `N` internal
    /// (all-pole) samples and the current input. The tail map `s` (eq. 16)
    /// shifts and appends `x − Σ a_j x_{N−j}`; the head map `r` (eq. 17)
    /// drops the input; `i` (eq. 18) reads it.
    pub fn essl_iir(f: &Lti, len: usize, output: PaperOutputMap) -> Result<Self> {
        let n = f.order();
        if n == 0 {
            return Err(Error::Invalid(
                "Essl's construction needs order N ≥ 1".into(),
            ));
        }
        let (a, b) = (f.a(), f.b());
        let mut s = DMatrix::zeros(n, n + 1);
        for k in 0..n - 1 {
            s[(k, k + 1)] = 1.0;
        }
        for j in 1..=n {
            s[(n - 1, n - j)] = -a[j];
        }
        s[(n - 1, n)] = 1.0;
        let r = DMatrix::from_fn(n, n + 1, |r, c| if c == r { 1.0 } else { 0.0 });
        let i = unit(n + 1, n);
        let o = match output {
            PaperOutputMap::Corrected => DVector::from_fn(n + 1, |k, _| {
                if k == n {
                    b[0]
                } else {
                    b[n - k] - b[0] * a[n - k]
                }
            }),
            PaperOutputMap::AsPrintedEq19 => {
                DVector::from_fn(n + 1, |k, _| if k == n { b[0] } else { b[n - k] })
            }
            PaperOutputMap::AsPrintedEq14 => {
                DVector::from_fn(n + 1, |k, _| if k + 1 >= n { 1.0 } else { 0.0 })
            }
        };
        Self::on_line(len, n + 1, s, r, i, o)
    }

    /// The state-space sheaf of a realization on any complex.
    ///
    /// Vertex stalk `ℝ^{n+1} ∋ (x, u)`, edge stalk `ℝⁿ`; across an edge the
    /// tail restricts by `[A | B]` and the head by `[I | 0]`, so consistency
    /// is exactly `x_head = A x_tail + B u_tail`. `i = (0, 1)`, `o = (C, D)`.
    pub fn from_state_space(complex: Complex, ss: &StateSpace) -> Result<Self> {
        let n = ss.order();
        let mut tail = DMatrix::zeros(n, n + 1);
        tail.view_mut((0, 0), (n, n)).copy_from(&ss.a);
        tail.set_column(n, &ss.b);
        let head = DMatrix::from_fn(n, n + 1, |r, col| if col == r { 1.0 } else { 0.0 });
        let nv = complex.n_vertices();
        let sheaf = CellularSheaf::uniform(complex, vec![n + 1; nv], tail, head)?;
        let mut o = DVector::zeros(n + 1);
        o.rows_mut(0, n).copy_from(&ss.c);
        o[n] = ss.d;
        Self::uniform_maps(sheaf, unit(n + 1, n), o)
    }

    /// Like [`new`](Self::new) with the same input and output map at every
    /// vertex, stored once.
    pub fn uniform_maps(
        sheaf: CellularSheaf,
        input: DVector<f64>,
        output: DVector<f64>,
    ) -> Result<Self> {
        let nv = sheaf.complex().n_vertices();
        if sheaf
            .vertex_dims()
            .iter()
            .any(|&d| d != input.len() || d != output.len())
        {
            return Err(Error::Invalid("map size mismatch".into()));
        }
        let (i, o) = (Arc::new(input), Arc::new(output));
        Ok(Self {
            sheaf,
            input_maps: vec![i; nv],
            output_maps: vec![o; nv],
        })
    }

    /// The state-space sheaf with a different `(A_e, B_e)` on every edge,
    /// e.g. a continuous-time system discretised over unequal time steps.
    pub fn from_state_space_edges(
        complex: Complex,
        edges: &[(DMatrix<f64>, DVector<f64>)],
        c: &DVector<f64>,
        d: f64,
    ) -> Result<Self> {
        let n = c.len();
        if edges.len() != complex.n_edges() {
            return Err(Error::Invalid("one (A, B) pair per edge".into()));
        }
        let head = DMatrix::from_fn(n, n + 1, |r, col| if col == r { 1.0 } else { 0.0 });
        let mut maps = Vec::with_capacity(edges.len());
        for (a, b) in edges {
            if a.shape() != (n, n) || b.len() != n {
                return Err(Error::Invalid("edge system has the wrong size".into()));
            }
            let mut tail = DMatrix::zeros(n, n + 1);
            tail.view_mut((0, 0), (n, n)).copy_from(a);
            tail.set_column(n, b);
            maps.push((tail, head.clone()));
        }
        let nv = complex.n_vertices();
        let sheaf = CellularSheaf::new(complex, vec![n + 1; nv], maps)?;
        let mut o = DVector::zeros(n + 1);
        o.rows_mut(0, n).copy_from(c);
        o[n] = d;
        Self::new(sheaf, vec![unit(n + 1, n); nv], vec![o; nv])
    }

    fn on_line(
        len: usize,
        dim: usize,
        tail: DMatrix<f64>,
        head: DMatrix<f64>,
        i: DVector<f64>,
        o: DVector<f64>,
    ) -> Result<Self> {
        let complex = Complex::line(len);
        let sheaf = CellularSheaf::uniform(complex, vec![dim; len], tail, head)?;
        Self::uniform_maps(sheaf, i, o)
    }

    /// The state sheaf.
    pub fn sheaf(&self) -> &CellularSheaf {
        &self.sheaf
    }

    /// The input map `i` at a vertex.
    pub fn input_map(&self, v: usize) -> &DVector<f64> {
        &self.input_maps[v]
    }

    /// The output map `o` at a vertex.
    pub fn output_map(&self, v: usize) -> &DVector<f64> {
        &self.output_maps[v]
    }

    /// Reads the input sample at every vertex of an assignment.
    pub fn inputs(&self, c: &DVector<f64>) -> Vec<f64> {
        self.read(c, &self.input_maps)
    }

    /// Reads the output sample at every vertex of an assignment.
    pub fn outputs(&self, c: &DVector<f64>) -> Vec<f64> {
        self.read(c, &self.output_maps)
    }

    fn read(&self, c: &DVector<f64>, maps: &[Arc<DVector<f64>>]) -> Vec<f64> {
        self.sheaf
            .split(c)
            .iter()
            .zip(maps)
            .map(|(s, m)| m.dot(s))
            .collect()
    }

    /// Classical filtering, viewed as **extending a section along a line**.
    ///
    /// Vertex 0 is pinned by `initial` (the value its stalk must restrict to
    /// on an imaginary incoming edge, i.e. the initial state) and its input.
    /// Then, edge by edge, the next stalk is the unique vector that restricts
    /// to what the previous stalk dictates *and* carries the next input:
    /// solve `[F_{h◁e}; i] c_{t+1} = [F_{t◁e} c_t; u_{t+1}]`.
    ///
    /// Requires the complex to be the line `0 → 1 → … → T−1` and the stacked
    /// head-map/input-map matrix to be invertible on every edge, which holds
    /// for all constructions in this crate.
    pub fn run_on_line(
        &self,
        u: &[f64],
        initial: &DVector<f64>,
    ) -> Result<(DVector<f64>, Vec<f64>)> {
        let cx = self.sheaf.complex();
        let t_len = cx.n_vertices();
        if u.len() != t_len {
            return Err(Error::Invalid("need one input sample per vertex".into()));
        }
        if t_len < 2 || cx.edges().iter().enumerate().any(|(k, &e)| e != (k, k + 1)) {
            return Err(Error::Invalid(
                "run_on_line needs a line complex 0→1→…".into(),
            ));
        }
        let order: Vec<usize> = (0..t_len - 1).collect();
        self.extend_along(0, &order, u, initial)
    }

    /// Filtering on a **rooted tree**: a history that branches (one past,
    /// several possible futures, or one source feeding several channels).
    ///
    /// Every edge must point away from `root`, so each other vertex has
    /// exactly one incoming edge, and the section is extended from the root
    /// outwards exactly as along a line. A tree never obstructs extension
    /// (`H¹ = 0`) and its sections are fixed by the root's initial value and
    /// the inputs: `dim H⁰ = V + N` for the state-space sheaf.
    pub fn run_on_tree(
        &self,
        root: usize,
        u: &[f64],
        initial: &DVector<f64>,
    ) -> Result<(DVector<f64>, Vec<f64>)> {
        let cx = self.sheaf.complex();
        let nv = cx.n_vertices();
        if u.len() != nv {
            return Err(Error::Invalid("need one input sample per vertex".into()));
        }
        if root >= nv || cx.n_edges() + 1 != nv {
            return Err(Error::Invalid(
                "a tree on V vertices has V − 1 edges".into(),
            ));
        }
        let mut incoming = vec![None; nv];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (e, &(t, h)) in cx.edges().iter().enumerate() {
            if h == root || incoming[h].replace(e).is_some() {
                return Err(Error::Invalid(format!(
                    "edge {e} does not point away from the root"
                )));
            }
            children[t].push(e);
        }
        // breadth-first from the root: every edge after its tail's own edge
        let mut order = Vec::with_capacity(nv - 1);
        let mut queue = std::collections::VecDeque::from([root]);
        while let Some(v) = queue.pop_front() {
            for &e in &children[v] {
                order.push(e);
                queue.push_back(cx.edges()[e].1);
            }
        }
        if order.len() + 1 != nv {
            return Err(Error::Invalid("the complex is not connected".into()));
        }
        self.extend_along(root, &order, u, initial)
    }

    /// Extends a section from `root` along `order` (each edge's tail already
    /// determined when the edge is reached).
    fn extend_along(
        &self,
        root: usize,
        order: &[usize],
        u: &[f64],
        initial: &DVector<f64>,
    ) -> Result<(DVector<f64>, Vec<f64>)> {
        let cx = self.sheaf.complex();
        let nv = cx.n_vertices();
        // Each edge's extension operator [P | g] is computed once from the
        // restriction maps and reused while the maps stay the same (always,
        // for a time-invariant filter; per edge for irregular sampling).
        // The section is written straight into one flat buffer.
        let offs = self.sheaf.vertex_offsets();
        let mut c = DVector::zeros(self.sheaf.dim_c0());
        let mut y = vec![0.0; nv];
        {
            // the root: [F_{h◁e}; i]⁻¹ [initial; u], with the maps of an
            // edge into the root's stalk (its first outgoing edge's head map
            // has the right shape for every construction in this crate)
            let d = self.input_maps[root].len();
            let head = order
                .first()
                .map(|&e| self.sheaf.head_map(e))
                .ok_or_else(|| Error::Invalid("need at least one edge".into()))?;
            if head.nrows() + 1 != d || head.ncols() != d || initial.len() != head.nrows() {
                return Err(Error::Invalid(
                    "root: initial value does not match the stalks".into(),
                ));
            }
            let mut m = DMatrix::zeros(d, d);
            m.view_mut((0, 0), (d - 1, d)).copy_from(head);
            m.set_row(d - 1, &self.input_maps[root].transpose());
            let mut rhs = DVector::zeros(d);
            rhs.rows_mut(0, d - 1).copy_from(initial);
            rhs[d - 1] = u[root];
            let c0 = m
                .lu()
                .solve(&rhs)
                .ok_or_else(|| Error::Singular("root: stalk not determined".into()))?;
            c.rows_mut(offs[root], d).copy_from(&c0);
            y[root] = self.output_maps[root].dot(&c0);
        }
        let data = c.as_mut_slice();
        let sparse = |o: &DVector<f64>| -> Vec<(usize, f64)> {
            o.iter()
                .copied()
                .enumerate()
                .filter(|&(_, x)| x != 0.0)
                .collect()
        };
        let mut step: Option<EdgeStep> = None;
        let mut out: Option<(usize, Vec<(usize, f64)>)> = None;
        let mut prev_edge: Option<usize> = None;
        for &e in order {
            let (v, w) = cx.edges()[e];
            let reuse = step.is_some()
                && prev_edge.is_some_and(|p| {
                    self.sheaf.same_maps(p, e)
                        && Arc::ptr_eq(&self.input_maps[cx.edges()[p].1], &self.input_maps[w])
                });
            if !reuse {
                step = Some(EdgeStep::new(
                    self.sheaf.head_map(e),
                    &self.input_maps[w],
                    Some(self.sheaf.tail_map(e)),
                    w,
                )?);
            }
            prev_edge = Some(e);
            let st = step.as_ref().expect("set above");
            let (dv, dw) = (self.input_maps[v].len(), st.g.len());
            // the tail's and the head's stalks are disjoint ranges of `data`
            let (prev, next): (&[f64], &mut [f64]) = if offs[v] < offs[w] {
                let (lo, hi) = data.split_at_mut(offs[w]);
                (&lo[offs[v]..offs[v] + dv], &mut hi[..dw])
            } else {
                let (lo, hi) = data.split_at_mut(offs[v]);
                (&hi[..dv], &mut lo[offs[w]..offs[w] + dw])
            };
            for (r, row) in st.rows.iter().enumerate() {
                let mut acc = st.g[r] * u[w];
                for &(j, p) in row {
                    acc += p * prev[j];
                }
                next[r] = acc;
            }
            let o = &self.output_maps[w];
            let same_out = out
                .as_ref()
                .is_some_and(|(k, _)| Arc::ptr_eq(&self.output_maps[*k], o));
            if !same_out {
                out = Some((w, sparse(o)));
            }
            let (_, ov) = out.as_ref().expect("set above");
            y[w] = ov.iter().map(|&(j, o)| o * next[j]).sum();
        }
        Ok((c, y))
    }

    /// The **extension operator** of edge `e`: the matrix `P` and vector `g`
    /// with `c_head = P c_tail + g u_head` for every section, computed from
    /// the restriction maps as `[P | g] = [F_{h◁e}; i]⁻¹ [F_{t◁e} 0; 0 1]`.
    /// This is all a device needs to stream the filter: one sparse
    /// matrix-vector product per sample (see `embedded/`).
    pub fn edge_operator(&self, e: usize) -> Result<(DMatrix<f64>, DVector<f64>)> {
        if e >= self.sheaf.complex().n_edges() {
            return Err(Error::Invalid(format!("no edge {e}")));
        }
        let (_, w) = self.sheaf.complex().edges()[e];
        let st = EdgeStep::new(
            self.sheaf.head_map(e),
            &self.input_maps[w],
            Some(self.sheaf.tail_map(e)),
            w,
        )?;
        let d = st.g.len();
        let dv = self.input_maps[self.sheaf.complex().edges()[e].0].len();
        let mut p = DMatrix::zeros(d, dv);
        for (r, row) in st.rows.iter().enumerate() {
            for &(j, v) in row {
                p[(r, j)] = v;
            }
        }
        Ok((p, DVector::from_vec(st.g)))
    }

    /// Zero-phase filtering: extend a section along the line, then along the
    /// same line with its **orientation reversed**, and reverse back
    /// (the sheaf version of `filtfilt`). The magnitude response is squared
    /// and the phase cancels, so features are not delayed.
    pub fn run_zero_phase(&self, u: &[f64]) -> Result<Vec<f64>> {
        let k0 = self.sheaf.head_map(0).nrows();
        let zero = DVector::zeros(k0);
        let (_, y) = self.run_on_line(u, &zero)?;
        let rev: Vec<f64> = y.into_iter().rev().collect();
        let (_, z) = self.run_on_line(&rev, &zero)?;
        Ok(z.into_iter().rev().collect())
    }

    /// A basis of the global sections of a filter on a line, built by
    /// streaming instead of by a null-space computation.
    ///
    /// On a line every section is determined by its initial edge value and
    /// its inputs, so `H⁰ ≅ ℝ^{k₀} ⊕ ℝ^{T}`, and the sections obtained from
    /// unit initial values and unit input impulses form a basis (not
    /// orthonormal). Cost `O(T²)` instead of the `O(T³)` of an SVD.
    pub fn line_section_basis(&self) -> Result<DMatrix<f64>> {
        let t_len = self.sheaf.complex().n_vertices();
        let k0 = self.sheaf.head_map(0).nrows();
        let mut basis = DMatrix::zeros(self.sheaf.dim_c0(), k0 + t_len);
        let zeros = vec![0.0; t_len];
        for k in 0..k0 {
            let mut init = DVector::zeros(k0);
            init[k] = 1.0;
            basis.set_column(k, &self.run_on_line(&zeros, &init)?.0);
        }
        let init = DVector::zeros(k0);
        for t in 0..t_len {
            let mut u = zeros.clone();
            u[t] = 1.0;
            basis.set_column(k0 + t, &self.run_on_line(&u, &init)?.0);
        }
        Ok(basis)
    }

    /// Finds a global section with prescribed inputs by solving one linear
    /// system on the **whole complex** at once:
    ///
    /// ```text
    ///   [ δ ; I ; P ] c = [ 0 ; u ; p ]
    /// ```
    ///
    /// where `I` stacks the input maps and `P c = p` are optional extra pins
    /// `(vertex, rows, values)` on single stalks (e.g. an initial state).
    /// Works on any complex, including cycles and trees, where no ordering
    /// of the computation exists. Returns the minimum-norm solution together
    /// with its nullity and residual so callers can tell "unique", "many"
    /// and "none" apart.
    pub fn solve_global(
        &self,
        u: &[f64],
        pins: &[(usize, DMatrix<f64>, DVector<f64>)],
    ) -> Result<GlobalSolve> {
        let pin_values: Vec<DVector<f64>> = pins.iter().map(|p| p.2.clone()).collect();
        let mut all = self.solve_global_many(&[u.to_vec()], pins, &[pin_values])?;
        Ok(all.remove(0))
    }

    /// [`solve_global`](Self::solve_global) for many right-hand sides at
    /// once: the system matrix depends only on the sheaf and on *which*
    /// stalks are pinned, so it is factored (one SVD) and reused.
    /// `pins` fixes the pinned rows; `pin_values[k]` gives their values for
    /// the `k`-th input (the values stored in `pins` are ignored).
    pub fn solve_global_many(
        &self,
        inputs: &[Vec<f64>],
        pins: &[(usize, DMatrix<f64>, DVector<f64>)],
        pin_values: &[Vec<DVector<f64>>],
    ) -> Result<Vec<GlobalSolve>> {
        let nv = self.sheaf.complex().n_vertices();
        if pin_values.len() != inputs.len() {
            return Err(Error::Invalid("one set of pin values per input".into()));
        }
        let vo = self.sheaf.vertex_offsets();
        let dims = self.sheaf.vertex_dims();
        let delta = self.sheaf.coboundary();
        let pin_rows: usize = pins.iter().map(|p| p.1.nrows()).sum();
        let rows = delta.nrows() + nv + pin_rows;
        let cols = self.sheaf.dim_c0();
        let mut m = DMatrix::zeros(rows, cols);
        m.view_mut((0, 0), delta.shape()).copy_from(&delta);
        let mut r = delta.nrows();
        for v in 0..nv {
            m.view_mut((r, vo[v]), (1, dims[v]))
                .copy_from(&self.input_maps[v].transpose());
            r += 1;
        }
        for (v, p, _) in pins {
            if *v >= nv || p.ncols() != dims[*v] {
                return Err(Error::Invalid("pin does not match its vertex stalk".into()));
            }
            m.view_mut((r, vo[*v]), p.shape()).copy_from(p);
            r += p.nrows();
        }
        let svd = Svd::new(&m);
        let tol = svd.default_tol();
        let nullity = cols - svd.rank(tol);
        let mut out = Vec::with_capacity(inputs.len());
        for (u, vals) in inputs.iter().zip(pin_values) {
            if u.len() != nv || vals.len() != pins.len() {
                return Err(Error::Invalid(
                    "need one input sample per vertex and one value per pin".into(),
                ));
            }
            let mut rhs = DVector::zeros(rows);
            rhs.rows_mut(delta.nrows(), nv).copy_from_slice(u);
            let mut r = delta.nrows() + nv;
            for ((_, p, _), val) in pins.iter().zip(vals) {
                if val.len() != p.nrows() {
                    return Err(Error::Invalid("pin value has the wrong length".into()));
                }
                rhs.rows_mut(r, val.len()).copy_from(val);
                r += val.len();
            }
            let c = svd.solve(&rhs, tol);
            let residual = (&m * &c - &rhs).norm();
            let outputs = self.outputs(&c);
            out.push(GlobalSolve {
                cochain: c,
                outputs,
                nullity,
                residual,
            });
        }
        Ok(out)
    }
}

fn unit(n: usize, k: usize) -> DVector<f64> {
    let mut v = DVector::zeros(n);
    v[k] = 1.0;
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_branching_history_is_one_section_of_a_tree() {
        // one shared past of 20 samples, then three different futures of 30
        let (past, fut, branches) = (20, 30, 3);
        let nv = past + branches * fut;
        let mut edges: Vec<(usize, usize)> = (1..past).map(|k| (k - 1, k)).collect();
        for b in 0..branches {
            let start = past + b * fut;
            edges.push((past - 1, start));
            edges.extend((1..fut).map(|k| (start + k - 1, start + k)));
        }
        let lti = crate::lti::Lti::new(&[0.2, 0.1, 0.05], &[1.0, -1.1, 0.5]).unwrap();
        let ss = StateSpace::direct_form_ii(&lti);
        let f = TopologicalFilter::from_state_space(Complex::new(nv, edges).unwrap(), &ss).unwrap();
        let u: Vec<f64> = (0..nv)
            .map(|k| ((k * 7919) % 13) as f64 / 6.0 - 1.0)
            .collect();
        let (c, y) = f.run_on_tree(0, &u, &DVector::zeros(2)).unwrap();
        assert!(f.sheaf().consistency_radius(&c) < 1e-12);
        for b in 0..branches {
            let start = past + b * fut;
            let path: Vec<usize> = (0..past).chain(start..start + fut).collect();
            let reference = lti.filter(&path.iter().map(|&k| u[k]).collect::<Vec<_>>());
            for (k, &v) in path.iter().enumerate() {
                assert!((y[v] - reference[k]).abs() < 1e-12);
            }
        }
        // a tree never obstructs: H¹ = 0 and dim H⁰ = V + N
        let small = TopologicalFilter::from_state_space(
            Complex::new(7, vec![(0, 1), (1, 2), (1, 3), (3, 4), (3, 5), (0, 6)]).unwrap(),
            &ss,
        )
        .unwrap();
        assert_eq!(small.sheaf().cohomology(), (7 + 2, 0));
    }

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn essl_corrected_is_the_direct_form_ii_state_space_sheaf() {
        let f = Lti::new(&[0.2, 0.4, 0.1], &[1.0, -0.6, 0.25]).unwrap();
        let essl = TopologicalFilter::essl_iir(&f, 6, PaperOutputMap::Corrected).unwrap();
        let ss =
            TopologicalFilter::from_state_space(Complex::line(6), &StateSpace::direct_form_ii(&f))
                .unwrap();
        for e in 0..5 {
            assert_eq!(essl.sheaf().tail_map(e), ss.sheaf().tail_map(e));
            assert_eq!(essl.sheaf().head_map(e), ss.sheaf().head_map(e));
        }
        for v in 0..6 {
            assert!((essl.output_map(v) - ss.output_map(v)).norm() < 1e-15);
            assert_eq!(essl.input_map(v), ss.input_map(v));
        }
    }

    #[test]
    fn streamed_basis_spans_the_global_sections() {
        let f = Lti::new(&[0.3, -0.1, 0.2], &[1.0, -0.5, 0.3]).unwrap();
        let tf = TopologicalFilter::essl_iir(&f, 12, PaperOutputMap::Corrected).unwrap();
        let b = tf.line_section_basis().unwrap();
        let k = tf.sheaf().global_sections();
        assert_eq!(b.ncols(), k.ncols());
        assert!((tf.sheaf().coboundary() * &b).norm() < 1e-12);
        assert_eq!(crate::numerical_rank(&b), b.ncols());
    }

    #[test]
    fn fir_sheaf_filters() {
        let b = [0.5, -0.25, 0.125, 1.0];
        let u: Vec<f64> = (0..20).map(|t| (t as f64 * 0.7).cos()).collect();
        let f = TopologicalFilter::robinson_fir(&b, u.len()).unwrap();
        let (_, y) = f.run_on_line(&u, &DVector::zeros(3)).unwrap();
        assert!(close(&y, &Lti::fir(&b).unwrap().filter(&u), 1e-12));
    }

    #[test]
    fn section_extension_gives_a_global_section() {
        let f = Lti::butterworth2_lowpass(0.15).unwrap();
        let u: Vec<f64> = (0..30)
            .map(|t| if t % 7 < 3 { 1.0 } else { -0.5 })
            .collect();
        let tf = TopologicalFilter::essl_iir(&f, u.len(), PaperOutputMap::Corrected).unwrap();
        let (c, y) = tf.run_on_line(&u, &DVector::zeros(2)).unwrap();
        assert!(tf.sheaf().consistency_radius(&c) < 1e-12);
        assert!(close(&tf.inputs(&c), &u, 1e-12));
        assert!(close(&y, &f.filter(&u), 1e-12));
    }

    #[test]
    fn global_solve_matches_streaming() {
        let f = Lti::new(&[1.0, 0.5, 0.2], &[1.0, -0.7, -0.1]).unwrap();
        let u: Vec<f64> = (0..25).map(|t| ((t * 13 % 9) as f64) / 4.0 - 1.0).collect();
        let tf = TopologicalFilter::essl_iir(&f, u.len(), PaperOutputMap::Corrected).unwrap();
        // without an initial condition the answer is not unique: N free states
        let free = tf.solve_global(&u, &[]).unwrap();
        assert_eq!(free.nullity, 2);
        let pin = (0, tf.sheaf().head_map(0).clone(), DVector::zeros(2));
        let g = tf.solve_global(&u, &[pin]).unwrap();
        assert_eq!(g.nullity, 0);
        assert!(g.residual < 1e-9);
        assert!(close(&g.outputs, &f.filter(&u), 1e-9));
    }

    #[test]
    fn printed_eq19_is_wrong_with_feedback_and_right_without() {
        let u: Vec<f64> = (0..20).map(|t| (t as f64).sin()).collect();
        let iir = Lti::new(&[1.0, 0.5], &[1.0, -0.4]).unwrap();
        let tf = TopologicalFilter::essl_iir(&iir, u.len(), PaperOutputMap::AsPrintedEq19).unwrap();
        let (_, y) = tf.run_on_line(&u, &DVector::zeros(1)).unwrap();
        assert!(!close(&y, &iir.filter(&u), 1e-3));
        // with a = (1, 0, …) the paper's map is fine
        let fir = Lti::new(&[1.0, 0.5], &[1.0, 0.0]).unwrap();
        let tf = TopologicalFilter::essl_iir(&fir, u.len(), PaperOutputMap::AsPrintedEq19).unwrap();
        let (_, y) = tf.run_on_line(&u, &DVector::zeros(1)).unwrap();
        assert!(close(&y, &fir.filter(&u), 1e-12));
    }
}
