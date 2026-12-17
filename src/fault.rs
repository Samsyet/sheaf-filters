//! Locating corrupted samples from inconsistency.
//!
//! Suppose a system is known to behave like a filter, and both its input and
//! its output are measured, say a sensor chain whose transfer function is known.
//! The clean measurements are the input and output of one global section.
//! A glitch in a sample makes the recorded data inconsistent: no section
//! reproduces it.
//!
//! We look for the global section whose input/output readings disagree with
//! the measurements on as few samples as possible. Minimising the
//! **ℓ¹ norm** of the disagreement (a convex stand-in for "fewest samples")
//! pushes the mismatch onto the corrupted samples and leaves the rest
//! (nearly) exactly fitted, so the residual locates each fault: in time, and
//! as input-side or output-side. This is a robust, sample-wise form of
//! minimising Robinson's consistency radius over the sections of the sheaf.
//!
//! The ℓ¹ problem is solved by iteratively reweighted least squares (IRLS).
//! The initial state is unknown and is estimated along with everything else.

use crate::linalg::Svd;
use crate::{Error, Result, TopologicalFilter};
use nalgebra::{DMatrix, DVector};

/// What [`locate_faults`] found.
#[derive(Debug, Clone)]
pub struct FaultReport {
    /// Input readings of the fitted section.
    pub fitted_inputs: Vec<f64>,
    /// Output readings of the fitted section.
    pub fitted_outputs: Vec<f64>,
    /// `measured − fitted` input, per sample.
    pub input_residuals: Vec<f64>,
    /// `measured − fitted` output, per sample.
    pub output_residuals: Vec<f64>,
}

impl FaultReport {
    /// Samples whose residual magnitude exceeds `threshold`, as
    /// `(sample, is_output, residual)`.
    pub fn flagged(&self, threshold: f64) -> Vec<(usize, bool, f64)> {
        let mut out = Vec::new();
        for (t, &r) in self.input_residuals.iter().enumerate() {
            if r.abs() > threshold {
                out.push((t, false, r));
            }
        }
        for (t, &r) in self.output_residuals.iter().enumerate() {
            if r.abs() > threshold {
                out.push((t, true, r));
            }
        }
        out.sort_by_key(|x| x.0);
        out
    }
}

/// Fits the measured input `u` and output `y` with a global section of the
/// filter's sheaf in the ℓ¹ sense (`iterations` rounds of IRLS), then
/// *debiases*: samples whose ℓ¹ residual exceeds `threshold` are treated as
/// faulty and dropped, and the section is refitted by ordinary least squares
/// on the remaining samples. The ℓ¹ step decides *where* the faults are; the
/// refit gives their *size* without the shrinkage the ℓ¹ penalty introduces.
pub fn locate_faults(
    filter: &TopologicalFilter,
    u: &[f64],
    y: &[f64],
    iterations: usize,
    threshold: f64,
) -> Result<FaultReport> {
    let sheaf = filter.sheaf();
    let nv = sheaf.complex().n_vertices();
    if u.len() != nv || y.len() != nv {
        return Err(Error::Invalid(
            "need one input and one output sample per vertex".into(),
        ));
    }
    // on a line the streamed basis is much cheaper than a null-space SVD
    let basis = filter
        .line_section_basis()
        .unwrap_or_else(|_| sheaf.global_sections());
    let vo = sheaf.vertex_offsets();
    let dims = sheaf.vertex_dims();
    // Φ: the observation operator, cochain ↦ (inputs, outputs)
    let mut phi = DMatrix::zeros(2 * nv, sheaf.dim_c0());
    for v in 0..nv {
        phi.view_mut((v, vo[v]), (1, dims[v]))
            .copy_from(&filter.input_map(v).transpose());
        phi.view_mut((nv + v, vo[v]), (1, dims[v]))
            .copy_from(&filter.output_map(v).transpose());
    }
    let g = phi * &basis;
    let obs = DVector::from_iterator(2 * nv, u.iter().chain(y).copied());
    let scale = obs.amax().max(1e-300);
    let eps = 1e-9 * scale;

    let mut w = DVector::from_element(2 * nv, 1.0);
    let mut z = DVector::zeros(g.ncols());
    for _ in 0..iterations.max(1) {
        z = weighted_lstsq(&g, &obs, &w)?;
        let r = &obs - &g * &z;
        w = r.map(|ri| 1.0 / ri.abs().max(eps));
    }
    // debias: refit on the samples the ℓ¹ fit trusts
    let r = &obs - &g * &z;
    let keep = r.map(|ri| if ri.abs() > threshold { 0.0 } else { 1.0 });
    z = weighted_lstsq(&g, &obs, &keep)?;
    let fit = &g * &z;
    let res = &obs - &fit;
    Ok(FaultReport {
        fitted_inputs: fit.rows(0, nv).iter().copied().collect(),
        fitted_outputs: fit.rows(nv, nv).iter().copied().collect(),
        input_residuals: res.rows(0, nv).iter().copied().collect(),
        output_residuals: res.rows(nv, nv).iter().copied().collect(),
    })
}

fn weighted_lstsq(g: &DMatrix<f64>, obs: &DVector<f64>, w: &DVector<f64>) -> Result<DVector<f64>> {
    let sw = w.map(f64::sqrt);
    let gw = DMatrix::from_fn(g.nrows(), g.ncols(), |i, j| g[(i, j)] * sw[i]);
    let ow = obs.component_mul(&sw);
    // Householder QR is ~20× cheaper than the SVD and is enough when the
    // weighted system has full column rank; fall back to the SVD otherwise.
    let n = gw.ncols();
    if gw.nrows() >= n {
        let qr = gw.clone().qr();
        let r = qr.r();
        let dmax = r.diagonal().amax();
        if dmax > 0.0 && r.diagonal().iter().all(|d| d.abs() > 1e-10 * dmax) {
            let mut qtb = ow.clone();
            qr.q_tr_mul(&mut qtb);
            if let Some(x) = r.solve_upper_triangular(&qtb.rows(0, n).into_owned()) {
                return Ok(x);
            }
        }
    }
    let svd = Svd::new(&gw);
    Ok(svd.solve(&ow, svd.default_tol()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Complex, Lti, StateSpace};

    #[test]
    fn finds_an_output_glitch_and_an_input_glitch() {
        let f = Lti::butterworth2_lowpass(0.08).unwrap();
        let t_len = 60;
        let u: Vec<f64> = (0..t_len)
            .map(|t| (0.3 * t as f64).sin() + 0.5 * (0.05 * t as f64).cos())
            .collect();
        let ss = StateSpace::direct_form_ii(&f);
        let x0 = DVector::from_vec(vec![0.4, -0.2]); // unknown to the solver
        let mut y = ss.simulate(&u, &x0);
        let mut u_meas = u.clone();
        y[20] += 0.8;
        u_meas[41] -= 1.0;
        let tf = crate::TopologicalFilter::from_state_space(Complex::line(t_len), &ss).unwrap();
        let rep = locate_faults(&tf, &u_meas, &y, 60, 0.05).unwrap();
        let flags = rep.flagged(0.05);
        assert_eq!(flags.len(), 2, "{flags:?}");
        assert_eq!((flags[0].0, flags[0].1), (20, true));
        assert!((flags[0].2 - 0.8).abs() < 1e-9);
        assert_eq!((flags[1].0, flags[1].1), (41, false));
        assert!((flags[1].2 + 1.0).abs() < 1e-9);
    }
}
