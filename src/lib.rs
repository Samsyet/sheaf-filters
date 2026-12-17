//! # sheaf-filters
//!
//! Linear digital filters as **cellular sheaves** over simplicial complexes, after
//! M. Robinson (*Topological Signal Processing*, 2014) and G. Essl,
//! *Topological IIR Filters Over Simplicial Topologies via Sheaves*,
//! IEEE Signal Processing Letters 27 (2020), 1215–1219.
//!
//! The central idea: put one vertex of a graph at every sample instant, attach
//! a small vector space (a *stalk*) of filter state to every vertex and edge,
//! and connect them with linear *restriction maps*. A signal is a valid
//! input/output trajectory of the filter exactly when it is a **global
//! section** of that sheaf, i.e. when it lies in the kernel of the sheaf
//! coboundary `δ`. Ordinary filtering is then "extend a section one edge at a
//! time", and everything that sheaf theory can say about sections (cohomology,
//! consistency, gluing around loops) becomes a statement about filters.
//!
//! Modules:
//! - [`applications`]: real filtering jobs (ECG clean-up, DTMF decoding, block streaming).
//! - [`complex`]: oriented 1-dimensional simplicial complexes (lines, cycles, trees) and their Betti numbers.
//! - [`sheaf`]: cellular sheaves, the coboundary, sheaf Laplacian, cohomology, consistency.
//! - [`lti`]: reference LTI filters (difference equation, frequency response, poles).
//! - [`realization`]: state-space realizations (direct form II, transposed DF-II, similarity transforms).
//! - [`filter_sheaf`]: topological filters, the Robinson/Essl constructions, section extension, global solves.
//! - [`irregular`]: matrix exponential and per-edge discretisation for irregularly sampled signals.
//! - [`periodic`]: filters on cycle complexes: periodic steady state and resonance detection.
//! - [`fault`]: locating corrupted samples as the inconsistency of a sheaf assignment.
//! - [`linalg`]: an accurate one-sided Jacobi SVD (rank, null spaces, least squares).
//! - [`plot`]: small SVG plotting helper used by the examples.
//! - [`prng`]: a tiny deterministic random number generator for demos.

pub mod applications;
pub mod complex;
pub mod fault;
pub mod filter_sheaf;
pub mod irregular;
pub mod linalg;
pub mod lti;
pub mod network;
pub mod periodic;
#[cfg(feature = "plot")]
pub mod plot;
pub mod prng;
pub mod qrs;
pub mod realization;
pub mod sheaf;
pub mod sparse;
pub mod wfdb;

pub use complex::Complex;
pub use filter_sheaf::{PaperOutputMap, TopologicalFilter};
pub use lti::Lti;
pub use realization::StateSpace;
pub use sheaf::CellularSheaf;

/// Errors reported by this crate.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The arguments describe an object that cannot exist (wrong sizes, bad indices...).
    Invalid(String),
    /// A linear system that must have exactly one solution has none or many.
    Singular(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(s) => write!(f, "invalid input: {s}"),
            Error::Singular(s) => write!(f, "singular system: {s}"),
        }
    }
}

impl std::error::Error for Error {}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Numerical rank of a matrix (Jacobi SVD, tolerance
/// `16 · max(rows, cols) · ε · σ_max`).
pub fn numerical_rank(m: &nalgebra::DMatrix<f64>) -> usize {
    if m.nrows() == 0 || m.ncols() == 0 {
        return 0;
    }
    let svd = linalg::Svd::new(m);
    svd.rank(svd.default_tol())
}

/// Orthonormal basis (as columns) of the null space of `m`.
pub fn null_space(m: &nalgebra::DMatrix<f64>) -> nalgebra::DMatrix<f64> {
    if m.ncols() == 0 {
        return nalgebra::DMatrix::zeros(0, 0);
    }
    let svd = linalg::Svd::new(m);
    svd.null_space(svd.default_tol())
}
