//! Irregular sampling: different restriction maps on every edge.
//!
//! Essl observes that a line complex has no metric, so "every irregularly
//! sampled real line is an example of the line complex", and the metric is
//! external to the construction. This module supplies the metric: a
//! continuous-time system `ẋ = A x + B u`, `y = C x + D u`, held input
//! between samples (zero-order hold), discretised **separately on each edge**
//! with that edge's time step:
//!
//! ```text
//!   A_e = exp(A Δt_e),   B_e = ∫₀^{Δt_e} exp(A s) ds · B
//! ```
//!
//! Both come out of one matrix exponential of the augmented matrix
//! `[[A, B], [0, 0]] Δt` (Van Loan's trick). The resulting sheaf is exact for
//! inputs that are constant between samples, whatever the spacing.

use crate::{Complex, Error, Result, TopologicalFilter};
use nalgebra::{DMatrix, DVector};

/// Matrix exponential by scaling and squaring with a diagonal Padé(8,8)
/// approximant (Golub & Van Loan, *Matrix Computations*, Alg. 11.3.1).
pub fn expm(a: &DMatrix<f64>) -> DMatrix<f64> {
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "expm needs a square matrix");
    let norm = (0..n)
        .map(|i| a.row(i).iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let j = if norm > 0.5 {
        (norm / 0.5).log2().ceil() as i32
    } else {
        0
    };
    let s = a / 2f64.powi(j);
    const Q: usize = 8;
    let id = DMatrix::<f64>::identity(n, n);
    let mut x = id.clone();
    let mut num = id.clone();
    let mut den = id.clone();
    let mut c = 1.0;
    for k in 1..=Q {
        c *= (Q - k + 1) as f64 / (((2 * Q - k + 1) * k) as f64);
        x = &s * &x;
        num += &x * c;
        if k % 2 == 0 {
            den += &x * c;
        } else {
            den -= &x * c;
        }
    }
    let mut f = den
        .lu()
        .solve(&num)
        .expect("Padé denominator is invertible for ‖A‖ ≤ 1/2");
    for _ in 0..j {
        f = &f * &f;
    }
    f
}

/// A continuous-time single-input single-output system.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousSystem {
    /// `n × n` dynamics.
    pub a: DMatrix<f64>,
    /// Input vector.
    pub b: DVector<f64>,
    /// Output vector.
    pub c: DVector<f64>,
    /// Feed-through.
    pub d: f64,
}

impl ContinuousSystem {
    /// Second-order Butterworth low-pass with cutoff `wc` rad/s:
    /// `H(s) = wc² / (s² + √2 wc s + wc²)`, in controllable form.
    pub fn butterworth2(wc: f64) -> Self {
        Self {
            a: DMatrix::from_row_slice(2, 2, &[0.0, 1.0, -wc * wc, -std::f64::consts::SQRT_2 * wc]),
            b: DVector::from_vec(vec![0.0, 1.0]),
            c: DVector::from_vec(vec![wc * wc, 0.0]),
            d: 0.0,
        }
    }

    /// Exact zero-order-hold discretisation over a step `dt`.
    pub fn zoh(&self, dt: f64) -> (DMatrix<f64>, DVector<f64>) {
        let n = self.a.nrows();
        let mut m = DMatrix::zeros(n + 1, n + 1);
        m.view_mut((0, 0), (n, n)).copy_from(&(&self.a * dt));
        m.view_mut((0, n), (n, 1)).copy_from(&(&self.b * dt));
        let e = expm(&m);
        (
            e.view((0, 0), (n, n)).into_owned(),
            e.view((0, n), (n, 1)).column(0).into_owned(),
        )
    }

    /// The topological filter of this system over a line whose vertices are
    /// the (strictly increasing) sample times.
    pub fn sheaf_on_times(&self, times: &[f64]) -> Result<TopologicalFilter> {
        if times.len() < 2
            || times
                .windows(2)
                .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
        {
            return Err(Error::Invalid(
                "sample times must be strictly increasing".into(),
            ));
        }
        let edges: Vec<_> = times.windows(2).map(|w| self.zoh(w[1] - w[0])).collect();
        TopologicalFilter::from_state_space_edges(
            Complex::line(times.len()),
            &edges,
            &self.c,
            self.d,
        )
    }

    /// Independent ground truth: classical RK4 integration of the ODE with the
    /// input held between samples, `substeps` RK4 steps per interval.
    pub fn rk4_held(&self, times: &[f64], u: &[f64], substeps: usize) -> Vec<f64> {
        let mut x = DVector::zeros(self.a.nrows());
        let mut y = Vec::with_capacity(times.len());
        for k in 0..times.len() {
            y.push(self.c.dot(&x) + self.d * u[k]);
            if k + 1 == times.len() {
                break;
            }
            let h = (times[k + 1] - times[k]) / substeps as f64;
            let f = |x: &DVector<f64>| &self.a * x + &self.b * u[k];
            for _ in 0..substeps {
                let k1 = f(&x);
                let k2 = f(&(&x + &k1 * (h / 2.0)));
                let k3 = f(&(&x + &k2 * (h / 2.0)));
                let k4 = f(&(&x + &k3 * h));
                x += (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6.0);
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expm_of_rotation_generator() {
        let th = 2.7;
        let a = DMatrix::from_row_slice(2, 2, &[0.0, -th, th, 0.0]);
        let e = expm(&a);
        let r = DMatrix::from_row_slice(2, 2, &[th.cos(), -th.sin(), th.sin(), th.cos()]);
        assert!((e - r).norm() < 1e-13);
    }

    #[test]
    fn expm_of_nilpotent_and_diagonal() {
        let n = DMatrix::from_row_slice(3, 3, &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        let want = DMatrix::from_row_slice(3, 3, &[1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
        assert!((expm(&n) - want).norm() < 1e-14);
        let d = DMatrix::from_diagonal(&DVector::from_vec(vec![-30.0, 0.1, 5.0]));
        let e = expm(&d);
        for (i, v) in [-30.0f64, 0.1, 5.0].iter().enumerate() {
            assert!(((e[(i, i)] - v.exp()) / v.exp()).abs() < 1e-12);
        }
    }

    #[test]
    fn irregular_sheaf_matches_rk4() {
        let sys = ContinuousSystem::butterworth2(2.0 * std::f64::consts::PI * 1.5);
        let times: [f64; 10] = [0.0, 0.03, 0.05, 0.2, 0.21, 0.4, 0.41, 0.43, 0.7, 0.75];
        let u: Vec<f64> = times.iter().map(|t| (7.0 * t).sin() + 0.3).collect();
        let f = sys.sheaf_on_times(&times).unwrap();
        let (c, y) = f.run_on_line(&u, &DVector::zeros(2)).unwrap();
        assert!(f.sheaf().consistency_radius(&c) < 1e-12);
        let truth = sys.rk4_held(&times, &u, 400);
        for (a, b) in y.iter().zip(&truth) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }
}
