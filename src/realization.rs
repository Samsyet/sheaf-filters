//! State-space realizations `x' = A x + B u`, `y = C x + D u`.
//!
//! One transfer function has infinitely many realizations (any invertible
//! change of state basis gives another). Essl builds his sheaf from the
//! controllable canonical form, i.e. direct form II; here every realization
//! gives a sheaf, and [`StateSpace::similarity`] shows they are all
//! isomorphic as sheaves while producing identical outputs.

use crate::{Error, Lti, Result};
use nalgebra::{DMatrix, DVector};

/// A single-input single-output discrete-time state-space system.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSpace {
    /// State transition, `n × n`.
    pub a: DMatrix<f64>,
    /// Input to state, length `n`.
    pub b: DVector<f64>,
    /// State to output, length `n` (used as a row).
    pub c: DVector<f64>,
    /// Direct feed-through.
    pub d: f64,
}

impl StateSpace {
    /// Checks dimensions and builds the system.
    pub fn new(a: DMatrix<f64>, b: DVector<f64>, c: DVector<f64>, d: f64) -> Result<Self> {
        let n = a.nrows();
        if a.ncols() != n || b.len() != n || c.len() != n {
            return Err(Error::Invalid("A must be n×n and B, C length n".into()));
        }
        Ok(Self { a, b, c, d })
    }

    /// State dimension `n`.
    pub fn order(&self) -> usize {
        self.a.nrows()
    }

    /// Direct form II = controllable canonical form, exactly Essl's eq. (10).
    ///
    /// The state is the window of the internal (all-pole) signal,
    /// `x = (w[t-N], …, w[t-1])`, so `w[t] = −Σ a_j w[t-j] + u[t]` and
    /// `y[t] = b₀ w[t] + Σ b_i w[t-i]`.
    pub fn direct_form_ii(f: &Lti) -> Self {
        let n = f.order();
        let (a, b) = (f.a(), f.b());
        let mut am = DMatrix::zeros(n, n);
        for k in 0..n.saturating_sub(1) {
            am[(k, k + 1)] = 1.0;
        }
        for k in 0..n {
            am[(n - 1, k)] = -a[n - k];
        }
        let mut bv = DVector::zeros(n);
        if n > 0 {
            bv[n - 1] = 1.0;
        }
        let cv = DVector::from_fn(n, |k, _| b[n - k] - b[0] * a[n - k]);
        Self {
            a: am,
            b: bv,
            c: cv,
            d: b[0],
        }
    }

    /// Transposed direct form II (observable canonical form):
    /// `y = b₀u + s₁`, `s_k ← (b_k − a_k b₀) u − a_k s₁ + s_{k+1}`.
    pub fn transposed_direct_form_ii(f: &Lti) -> Self {
        let n = f.order();
        let (a, b) = (f.a(), f.b());
        let mut am = DMatrix::zeros(n, n);
        for k in 0..n {
            am[(k, 0)] = -a[k + 1];
            if k + 1 < n {
                am[(k, k + 1)] = 1.0;
            }
        }
        let bv = DVector::from_fn(n, |k, _| b[k + 1] - a[k + 1] * b[0]);
        let mut cv = DVector::zeros(n);
        if n > 0 {
            cv[0] = 1.0;
        }
        Self {
            a: am,
            b: bv,
            c: cv,
            d: b[0],
        }
    }

    /// The same system in the state basis `x = T x'`:
    /// `(T⁻¹AT, T⁻¹B, CT, D)`.
    pub fn similarity(&self, t: &DMatrix<f64>) -> Result<Self> {
        let ti = t
            .clone()
            .try_inverse()
            .ok_or_else(|| Error::Singular("change of basis is not invertible".into()))?;
        Ok(Self {
            a: &ti * &self.a * t,
            b: &ti * &self.b,
            c: t.transpose() * &self.c,
            d: self.d,
        })
    }

    /// Simulates from initial state `x0`, returning the outputs.
    pub fn simulate(&self, u: &[f64], x0: &DVector<f64>) -> Vec<f64> {
        let mut x = x0.clone();
        let mut y = Vec::with_capacity(u.len());
        for &ut in u {
            y.push(self.c.dot(&x) + self.d * ut);
            x = &self.a * &x + &self.b * ut;
        }
        y
    }

    /// Series connection: the output of `self` drives `next`.
    ///
    /// With `x = (x₁, x₂)`: `A = [[A₁, 0], [B₂C₁, A₂]]`, `B = (B₁, B₂D₁)`,
    /// `C = (D₂C₁, C₂)`, `D = D₂D₁`. As sheaves this is a direct sum of the
    /// two state stalks over the same line, glued by the coupling block.
    pub fn series(&self, next: &StateSpace) -> StateSpace {
        let (n1, n2) = (self.order(), next.order());
        let n = n1 + n2;
        let mut a = DMatrix::zeros(n, n);
        a.view_mut((0, 0), (n1, n1)).copy_from(&self.a);
        a.view_mut((n1, n1), (n2, n2)).copy_from(&next.a);
        a.view_mut((n1, 0), (n2, n1))
            .copy_from(&(&next.b * self.c.transpose()));
        let mut b = DVector::zeros(n);
        b.rows_mut(0, n1).copy_from(&self.b);
        b.rows_mut(n1, n2).copy_from(&(&next.b * self.d));
        let mut c = DVector::zeros(n);
        c.rows_mut(0, n1).copy_from(&(&self.c * next.d));
        c.rows_mut(n1, n2).copy_from(&next.c);
        StateSpace {
            a,
            b,
            c,
            d: self.d * next.d,
        }
    }

    /// A chain of sections (e.g. second-order sections) as one realization,
    /// each section in direct form II.
    pub fn cascade(sections: &[Lti]) -> Result<StateSpace> {
        let mut it = sections.iter();
        let first = it
            .next()
            .ok_or_else(|| Error::Invalid("empty cascade".into()))?;
        Ok(it.fold(Self::direct_form_ii(first), |acc, s| {
            acc.series(&Self::direct_form_ii(s))
        }))
    }

    /// Simulates from rest.
    pub fn simulate_from_rest(&self, u: &[f64]) -> Vec<f64> {
        self.simulate(u, &DVector::zeros(self.order()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_equals_filtering_in_turn() {
        let secs = [
            Lti::new(&[0.5, 0.2], &[1.0, -0.3]).unwrap(),
            Lti::new(&[1.0, -1.0, 0.5], &[1.0, -0.5, 0.2]).unwrap(),
            Lti::new(&[0.0, 1.0], &[1.0, 0.4]).unwrap(),
        ];
        let u: Vec<f64> = (0..60).map(|t| ((t * 5 % 13) as f64) - 6.0).collect();
        let mut want = u.clone();
        for s in &secs {
            want = s.filter(&want);
        }
        let y = StateSpace::cascade(&secs).unwrap().simulate_from_rest(&u);
        for (p, q) in y.iter().zip(&want) {
            assert!((p - q).abs() < 1e-10);
        }
    }

    #[test]
    fn realizations_match_difference_equation() {
        let f = Lti::new(&[0.3, -0.2, 0.5, 0.1], &[1.0, -0.4, 0.2, -0.05]).unwrap();
        let u: Vec<f64> = (0..50).map(|t| ((t * 7 % 11) as f64) - 5.0).collect();
        let reference = f.filter(&u);
        for ss in [
            StateSpace::direct_form_ii(&f),
            StateSpace::transposed_direct_form_ii(&f),
        ] {
            let y = ss.simulate_from_rest(&u);
            for (p, q) in y.iter().zip(&reference) {
                assert!((p - q).abs() < 1e-12);
            }
        }
    }
}
