//! Reference linear time-invariant filters, independent of any sheaf code.
//!
//! Convention (as in MATLAB `filter` / SciPy `lfilter`):
//!
//! ```text
//!   a₀ y[n] = Σ_{i=0}^{N} b_i x[n-i] − Σ_{j=1}^{N} a_j y[n-j]
//! ```
//!
//! Coefficients are normalised so that `a₀ = 1` and padded so `b` and `a`
//! both have length `N + 1`, matching Essl's eq. (15).

use crate::{Error, Result};
use nalgebra::{Complex as C64, DMatrix};

/// A rational transfer function `H(z) = B(z⁻¹) / A(z⁻¹)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Lti {
    b: Vec<f64>,
    a: Vec<f64>,
}

impl Lti {
    /// Creates a filter; `a[0]` must be non-zero and is normalised to 1.
    pub fn new(b: &[f64], a: &[f64]) -> Result<Self> {
        if b.is_empty() || a.is_empty() {
            return Err(Error::Invalid("b and a must be non-empty".into()));
        }
        if a[0] == 0.0 {
            return Err(Error::Invalid("a[0] must be non-zero".into()));
        }
        let n = b.len().max(a.len());
        let mut bb = vec![0.0; n];
        let mut aa = vec![0.0; n];
        for (i, &v) in b.iter().enumerate() {
            bb[i] = v / a[0];
        }
        for (i, &v) in a.iter().enumerate() {
            aa[i] = v / a[0];
        }
        Ok(Self { b: bb, a: aa })
    }

    /// A pure FIR filter.
    pub fn fir(b: &[f64]) -> Result<Self> {
        Self::new(b, &[1.0])
    }

    /// Feed-forward coefficients `b₀ … b_N`.
    pub fn b(&self) -> &[f64] {
        &self.b
    }

    /// Feedback coefficients `1, a₁ … a_N`.
    pub fn a(&self) -> &[f64] {
        &self.a
    }

    /// The order `N` (number of delays).
    pub fn order(&self) -> usize {
        self.b.len() - 1
    }

    /// Runs the difference equation from rest (direct form I).
    pub fn filter(&self, x: &[f64]) -> Vec<f64> {
        let n = self.order();
        let mut y = vec![0.0; x.len()];
        for t in 0..x.len() {
            let mut acc = 0.0;
            for i in 0..=n.min(t) {
                acc += self.b[i] * x[t - i];
            }
            for j in 1..=n.min(t) {
                acc -= self.a[j] * y[t - j];
            }
            y[t] = acc;
        }
        y
    }

    /// The first `len` samples of the impulse response.
    pub fn impulse_response(&self, len: usize) -> Vec<f64> {
        let mut x = vec![0.0; len];
        if len > 0 {
            x[0] = 1.0;
        }
        self.filter(&x)
    }

    /// `H(e^{jω})`.
    pub fn frequency_response(&self, omega: f64) -> C64<f64> {
        let z1 = C64::from_polar(1.0, -omega); // z^{-1}
        let eval = |c: &[f64]| {
            c.iter()
                .rev()
                .fold(C64::new(0.0, 0.0), |acc, &ci| acc * z1 + ci)
        };
        eval(&self.b) / eval(&self.a)
    }

    /// Poles: roots of `z^N + a₁ z^{N-1} + … + a_N`, from the companion matrix.
    pub fn poles(&self) -> Vec<C64<f64>> {
        let n = self.order();
        if n == 0 || self.a[1..].iter().all(|&v| v == 0.0) {
            return vec![C64::new(0.0, 0.0); n];
        }
        let mut m = DMatrix::zeros(n, n);
        for j in 0..n {
            m[(0, j)] = -self.a[j + 1];
        }
        for i in 1..n {
            m[(i, i - 1)] = 1.0;
        }
        m.complex_eigenvalues().iter().copied().collect()
    }

    /// True when every pole lies strictly inside the unit circle.
    pub fn is_stable(&self) -> bool {
        self.poles().iter().all(|p| p.norm() < 1.0)
    }

    /// Builds the monic polynomial with the given roots (complex roots must
    /// come in conjugate pairs) and returns its real coefficients.
    pub fn poly_from_roots(roots: &[C64<f64>]) -> Vec<f64> {
        let mut c = vec![C64::new(1.0, 0.0)];
        for &r in roots {
            let mut next = vec![C64::new(0.0, 0.0); c.len() + 1];
            for (i, &ci) in c.iter().enumerate() {
                next[i] += ci;
                next[i + 1] -= ci * r;
            }
            c = next;
        }
        c.into_iter().map(|v| v.re).collect()
    }

    /// Second-order Butterworth low-pass, bilinear transform with prewarping;
    /// `fc` is the cutoff as a fraction of the sample rate (0 < fc < 0.5).
    pub fn butterworth2_lowpass(fc: f64) -> Result<Self> {
        if !(fc > 0.0 && fc < 0.5) {
            return Err(Error::Invalid("cutoff must be in (0, 0.5)".into()));
        }
        let k = (std::f64::consts::PI * fc).tan();
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let norm = 1.0 / (1.0 + k / q + k * k);
        let b0 = k * k * norm;
        Self::new(
            &[b0, 2.0 * b0, b0],
            &[
                1.0,
                2.0 * (k * k - 1.0) * norm,
                (1.0 - k / q + k * k) * norm,
            ],
        )
    }

    /// One of the RBJ "Audio EQ Cookbook" biquads. `f0` is the centre or
    /// corner frequency as a fraction of the sample rate.
    pub fn biquad(kind: Biquad, f0: f64, q: f64) -> Result<Self> {
        if !(f0 > 0.0 && f0 < 0.5 && q > 0.0) {
            return Err(Error::Invalid("need 0 < f0 < 0.5 and q > 0".into()));
        }
        let w = 2.0 * std::f64::consts::PI * f0;
        let (sw, cw) = w.sin_cos();
        let alpha = sw / (2.0 * q);
        let a = [1.0 + alpha, -2.0 * cw, 1.0 - alpha];
        let b = match kind {
            Biquad::Lowpass => [(1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0],
            Biquad::Highpass => [(1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0],
            Biquad::Bandpass => [alpha, 0.0, -alpha],
            Biquad::Notch => [1.0, -2.0 * cw, 1.0],
        };
        Self::new(&b, &a)
    }

    /// Butterworth low- or high-pass of any order as second-order sections
    /// (plus one first-order section for odd orders): analog prototype
    /// poles, bilinear transform, cutoff `fc` (fraction of the sample rate)
    /// prewarped so the −3 dB point lands exactly on it.
    pub fn butterworth(order: usize, fc: f64, highpass: bool) -> Result<Vec<Self>> {
        if order == 0 || !(fc > 0.0 && fc < 0.5) {
            return Err(Error::Invalid("need order ≥ 1 and 0 < fc < 0.5".into()));
        }
        let k = (std::f64::consts::PI * fc).tan();
        let mut out = Vec::new();
        for i in 0..order / 2 {
            // analog section s² + a₁ s + 1, a₁ = 2 sin((2i+1)π / 2n)
            let a1 = 2.0 * ((2 * i + 1) as f64 * std::f64::consts::PI / (2 * order) as f64).sin();
            let den = [
                1.0 + a1 * k + k * k,
                2.0 * (k * k - 1.0),
                1.0 - a1 * k + k * k,
            ];
            let num = if highpass {
                [1.0, -2.0, 1.0]
            } else {
                [k * k, 2.0 * k * k, k * k]
            };
            out.push(Self::new(&num, &den)?);
        }
        if order % 2 == 1 {
            let den = [1.0 + k, k - 1.0];
            let num = if highpass { [1.0, -1.0] } else { [k, k] };
            out.push(Self::new(&num, &den)?);
        }
        Ok(out)
    }
}

/// The RBJ biquad shapes offered by [`Lti::biquad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Biquad {
    /// Second-order low-pass.
    Lowpass,
    /// Second-order high-pass.
    Highpass,
    /// Band-pass with 0 dB peak gain.
    Bandpass,
    /// Notch (band-stop) with unit gain away from `f0`.
    Notch,
}

/// Gain of a cascade of sections at `ω`.
pub fn cascade_gain(sections: &[Lti], omega: f64) -> f64 {
    sections
        .iter()
        .map(|s| s.frequency_response(omega).norm())
        .product()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_pole_impulse_response() {
        let f = Lti::new(&[1.0], &[1.0, -0.5]).unwrap();
        let h = f.impulse_response(6);
        for (n, v) in h.iter().enumerate() {
            assert!((v - 0.5f64.powi(n as i32)).abs() < 1e-15);
        }
    }

    #[test]
    fn butterworth_has_unit_dc_gain_and_half_power_at_cutoff() {
        let f = Lti::butterworth2_lowpass(0.1).unwrap();
        assert!((f.frequency_response(0.0).norm() - 1.0).abs() < 1e-12);
        let g = f
            .frequency_response(2.0 * std::f64::consts::PI * 0.1)
            .norm();
        assert!((g - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        assert!(f.is_stable());
    }

    #[test]
    fn butterworth_any_order() {
        use std::f64::consts::{FRAC_1_SQRT_2, PI};
        for order in 1..=7 {
            for hp in [false, true] {
                let sos = Lti::butterworth(order, 0.12, hp).unwrap();
                let at = |f: f64| cascade_gain(&sos, 2.0 * PI * f);
                assert!((at(0.12) - FRAC_1_SQRT_2).abs() < 1e-10, "order {order}");
                let pass = if hp { at(0.4999) } else { at(0.0) };
                assert!((pass - 1.0).abs() < 1e-6);
                // maximally flat: the stop-band falls off as 6·order dB/octave
                let stop = if hp { at(0.01) } else { at(0.45) };
                assert!(stop < 0.1);
                assert!(sos.iter().all(Lti::is_stable));
            }
        }
    }

    #[test]
    fn rbj_notch_and_bandpass() {
        use std::f64::consts::PI;
        let n = Lti::biquad(Biquad::Notch, 0.1, 10.0).unwrap();
        assert!(n.frequency_response(2.0 * PI * 0.1).norm() < 1e-12);
        assert!((n.frequency_response(0.0).norm() - 1.0).abs() < 1e-12);
        let b = Lti::biquad(Biquad::Bandpass, 0.1, 10.0).unwrap();
        assert!((b.frequency_response(2.0 * PI * 0.1).norm() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn poles_round_trip() {
        let roots = [
            C64::from_polar(0.9, 0.4),
            C64::from_polar(0.9, -0.4),
            C64::new(-0.3, 0.0),
        ];
        let a = Lti::poly_from_roots(&roots);
        let f = Lti::new(&[1.0], &a).unwrap();
        let mut p = f.poles();
        p.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
        let mut r = roots.to_vec();
        r.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
        for (x, y) in p.iter().zip(&r) {
            assert!((x - y).norm() < 1e-10);
        }
    }
}
