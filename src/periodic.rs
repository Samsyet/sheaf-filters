//! Filters on a **cycle**: the loop case, done with sheaf cohomology.
//!
//! Gluing the end of a line of `P` samples back to its start gives the cycle
//! complex `C_P`. A global section of the state-space sheaf on `C_P` is a
//! trajectory that returns to its own starting state after `P` steps: a
//! `P`-periodic input/output pair. There is no "first" vertex to start a
//! recursion from, so the answer has to come from the global linear system,
//! and its solvability is a topological question:
//!
//! * Going once round the loop multiplies the state by the **monodromy**
//!   `A^P`. With input `u`, the closing condition is
//!   `(I − A^P) x₀ = Σ_k A^{P−1−k} B u_k`.
//! * So the periodic response to a periodic input is unique exactly when
//!   `I − A^P` is invertible, i.e. no pole is a `P`-th root of unity.
//!   When a pole sits on one (a resonance at a frequency the loop supports),
//!   sections are either non-unique or do not exist.
//! * Whatever the maps, `dim H⁰ − dim H¹ = dim C⁰ − dim C¹ = P(n+1) − Pn = P`
//!   (Euler characteristic).
//!
//! When the solution is unique it is the steady state the filter settles
//! into, so sampling `H(e^{jω})` at `ω = 2πk/P` can be read off the sections.

use crate::filter_sheaf::GlobalSolve;
use crate::{Complex, Result, StateSpace, TopologicalFilter};
use nalgebra::DMatrix;

/// The state-space filter sheaf on the cycle of length `p`.
pub fn cycle_filter(ss: &StateSpace, p: usize) -> Result<TopologicalFilter> {
    TopologicalFilter::from_state_space(Complex::cycle(p)?, ss)
}

/// The monodromy `A^P`: what one trip round the loop does to the state.
pub fn monodromy(ss: &StateSpace, p: usize) -> DMatrix<f64> {
    let mut m = DMatrix::identity(ss.order(), ss.order());
    for _ in 0..p {
        m = &ss.a * m;
    }
    m
}

/// True when every `P`-periodic input has exactly one `P`-periodic response
/// (`I − A^P` invertible).
///
/// The test is `σ_min(I − A^P) > tol · (1 + ‖A^P‖)`, an absolute-scale check:
/// at an exact resonance `I − A^P` is zero up to rounding, so a rank test
/// relative to its own largest singular value would be fooled.
pub fn has_unique_periodic_response(ss: &StateSpace, p: usize) -> bool {
    let n = ss.order();
    if n == 0 {
        return true;
    }
    let mp = monodromy(ss, p);
    let scale = 1.0 + mp.norm();
    let m = DMatrix::identity(n, n) - mp;
    m.svd(false, false).singular_values.min() > 1e-9 * scale
}

/// Solves for the periodic response to one period `u` of a periodic input,
/// as a global section on the cycle complex.
pub fn periodic_response(ss: &StateSpace, u: &[f64]) -> Result<GlobalSolve> {
    cycle_filter(ss, u.len())?.solve_global(u, &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Lti;
    use std::f64::consts::PI;

    #[test]
    fn periodic_sections_sample_the_frequency_response() {
        let f = Lti::butterworth2_lowpass(0.12).unwrap();
        let ss = StateSpace::direct_form_ii(&f);
        let p = 32;
        for k in 0..p / 2 {
            let w = 2.0 * PI * k as f64 / p as f64;
            let u: Vec<f64> = (0..p).map(|t| (w * t as f64).cos()).collect();
            let g = periodic_response(&ss, &u).unwrap();
            assert_eq!(g.nullity, 0);
            let h = f.frequency_response(w);
            for (t, y) in g.outputs.iter().enumerate() {
                let want = h.norm() * (w * t as f64 + h.arg()).cos();
                assert!((y - want).abs() < 1e-9, "k={k} t={t}: {y} vs {want}");
            }
        }
    }

    #[test]
    fn euler_characteristic_is_the_period() {
        let f = Lti::new(&[0.3, 0.1, -0.2], &[1.0, -1.1, 0.5]).unwrap();
        for p in 2..12 {
            let tf = cycle_filter(&StateSpace::transposed_direct_form_ii(&f), p).unwrap();
            let (h0, h1) = tf.sheaf().cohomology();
            assert_eq!(h0 as i64 - h1 as i64, p as i64);
        }
    }

    #[test]
    fn resonance_is_detected_topologically() {
        // poles exactly at e^{±2πi/8}: an undamped oscillator with period 8
        let p = 8;
        let th = 2.0 * PI / p as f64;
        let f = Lti::new(&[1.0], &[1.0, -2.0 * th.cos(), 1.0]).unwrap();
        let ss = StateSpace::direct_form_ii(&f);
        assert!(!has_unique_periodic_response(&ss, p));
        assert!(has_unique_periodic_response(&ss, p + 1));
        // zero input: a 2-dimensional family of free oscillations survives the loop
        let g = periodic_response(&ss, &vec![0.0; p]).unwrap();
        assert_eq!(g.nullity, 2);
        // driving it at its own frequency: no periodic response exists
        let u: Vec<f64> = (0..p).map(|t| (th * t as f64).cos()).collect();
        let g = periodic_response(&ss, &u).unwrap();
        assert!(g.residual > 1e-3);
    }
}
