//! Sheaf filters in 32-bit fixed point, for microcontrollers: `no_std`, no
//! heap, no floating point.
//!
//! A filter sheaf on a line is streamed by its **extension operator**: each
//! new stalk is `c_next = P c + g u`, where `[P | g]` is computed from the
//! sheaf's restriction maps (`TopologicalFilter::edge_operator` in the main
//! crate). `build.rs` computes these operators in `f64` with the main library
//! and stores them here as Q3.28 constants, with `P` sparse. The device only
//! does one small sparse matrix-vector product per sample.
//!
//! On top of that, [`Detector`] is a streaming, integer-only version of the
//! main crate's heartbeat detector: a 5–15 Hz band-pass sheaf, a derivative
//! sheaf, squaring and a 150 ms integrator sheaf, followed by adaptive
//! thresholds with search-back and T-wave rejection. It is fixed at 360 Hz,
//! the rate of the MIT-BIH databases.

#![no_std]
#![forbid(unsafe_code)]

/// A sheaf extension operator in fixed point: `c_next = P c + g u`,
/// output `y = o · c`. `P` is stored row-wise sparse.
#[derive(Debug)]
pub struct Operator<const D: usize> {
    /// Start of each row of `P` in `cols`/`vals` (length `D + 1`).
    pub rows: &'static [usize],
    /// Column of each stored entry of `P`.
    pub cols: &'static [usize],
    /// Value of each stored entry of `P` (Q3.28).
    pub vals: &'static [i32],
    /// The input column `g` (Q3.28).
    pub g: [i32; D],
    /// Nonzero entries `(index, value)` of the output map `o` (Q3.28).
    pub out: &'static [(usize, i32)],
}

include!(concat!(env!("OUT_DIR"), "/coeffs.rs"));

/// `(acc + ½) >> COEF_BITS`, saturated to `i32`.
fn rescale(acc: i64) -> i32 {
    let v = (acc + (1 << (COEF_BITS - 1))) >> COEF_BITS;
    v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// A filter sheaf being streamed: the current stalk and its operator.
#[derive(Debug)]
pub struct Stream<const D: usize> {
    op: &'static Operator<D>,
    cur: [i32; D],
}

impl<const D: usize> Stream<D> {
    /// Starts at rest (zero stalk).
    pub const fn new(op: &'static Operator<D>) -> Self {
        Self { op, cur: [0; D] }
    }

    /// Extends the section by one edge with input `u` and returns the output
    /// read off the new stalk. Inputs and outputs share one fixed-point scale.
    pub fn push(&mut self, u: i32) -> i32 {
        let op = self.op;
        let mut next = [0i32; D];
        for (r, slot) in next.iter_mut().enumerate() {
            let mut acc = i64::from(op.g[r]) * i64::from(u);
            for k in op.rows[r]..op.rows[r + 1] {
                acc += i64::from(op.vals[k]) * i64::from(self.cur[op.cols[k]]);
            }
            *slot = rescale(acc);
        }
        self.cur = next;
        rescale(
            op.out
                .iter()
                .map(|&(j, o)| i64::from(o) * i64::from(self.cur[j]))
                .sum(),
        )
    }
}

fn macs<const D: usize>(op: &Operator<D>) -> usize {
    op.vals.len() + op.g.iter().filter(|&&v| v != 0).count() + op.out.len()
}

/// Multiply-accumulates the detector's three sheaves need per sample.
pub fn macs_per_sample() -> usize {
    macs(&BANDPASS) + macs(&DERIVATIVE) + macs(&INTEGRATOR)
}

/// Samples per second the detector is built for.
pub const FS: usize = 360;
/// Fractional bits given to an input sample (ADC units).
pub const SIGNAL_BITS: u32 = 12;

const fn ms(t: usize) -> usize {
    (t * FS + 500) / 1000
}
const REFRACTORY: usize = ms(200);
const LEARN: usize = ms(2000);
const T_WAVE: usize = ms(360);
const SLOPE_HALF: usize = ms(75);
const R_HALF: usize = ms(100);
/// Delay of the causal derivative (centre of its 5 taps).
const DER_DELAY: usize = 2;
const HIST: usize = 256;
const MAX_CANDS: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
struct Candidate {
    /// Index of the integrator peak.
    at: usize,
    /// Its height.
    val: i64,
    /// Steepest slope nearby (for T-wave rejection).
    slope: i64,
    /// Where the beat lies in the input signal.
    r: usize,
}

/// A streaming heartbeat detector at 360 Hz, integer-only.
///
/// Feed it one ECG sample at a time (ADC units, 200 per mV for MIT-BIH);
/// it reports each beat's position in the input stream about 0.2–0.4 s
/// after the beat, once the peak is confirmed.
#[derive(Debug)]
pub struct Detector {
    bandpass: Stream<BANDPASS_DIM>,
    derivative: Stream<DERIVATIVE_DIM>,
    integrator: Stream<INTEGRATOR_DIM>,
    n: usize,
    bp_hist: [i32; HIST],
    der_hist: [i32; HIST],
    prev_mwi: i64,
    open: Option<(usize, i64)>,
    // learning phase
    learn_max: i64,
    learn_sum: i64,
    pending: [Candidate; MAX_CANDS],
    n_pending: usize,
    // thresholds
    spk: i64,
    npk: i64,
    // beats
    last_qrs: Option<usize>,
    last_slope: i64,
    rr: [usize; 8],
    n_rr: usize,
    since: [Candidate; MAX_CANDS],
    n_since: usize,
}

impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}

impl Detector {
    /// A detector at rest.
    pub const fn new() -> Self {
        Self {
            bandpass: Stream::new(&BANDPASS),
            derivative: Stream::new(&DERIVATIVE),
            integrator: Stream::new(&INTEGRATOR),
            n: 0,
            bp_hist: [0; HIST],
            der_hist: [0; HIST],
            prev_mwi: 0,
            open: None,
            learn_max: 0,
            learn_sum: 0,
            pending: [Candidate {
                at: 0,
                val: 0,
                slope: 0,
                r: 0,
            }; MAX_CANDS],
            n_pending: 0,
            spk: 0,
            npk: 0,
            last_qrs: None,
            last_slope: 0,
            rr: [0; 8],
            n_rr: 0,
            since: [Candidate {
                at: 0,
                val: 0,
                slope: 0,
                r: 0,
            }; MAX_CANDS],
            n_since: 0,
        }
    }

    fn threshold(&self) -> i64 {
        self.npk + ((self.spk - self.npk) >> 2)
    }

    /// Feeds one sample; calls `on_beat` with the input-stream position of
    /// every beat this sample confirms (usually none, sometimes one, a few
    /// at the end of the 2 s learning period).
    pub fn push(&mut self, sample: i16, mut on_beat: impl FnMut(usize)) {
        let u = i32::from(sample) << SIGNAL_BITS;
        let bp = self.bandpass.push(u);
        let der = self.derivative.push(bp);
        let d = i64::from(der >> 6);
        let sq = (d * d).min(i64::from(i32::MAX)) as i32;
        let mwi = i64::from(self.integrator.push(sq));
        let n = self.n;
        self.bp_hist[n % HIST] = bp;
        self.der_hist[n % HIST] = der;
        self.n += 1;

        if n < LEARN {
            self.learn_max = self.learn_max.max(mwi);
            self.learn_sum += mwi;
        } else if n == LEARN {
            self.spk = self.learn_max / 3;
            self.npk = self.learn_sum / LEARN as i64 / 2;
        }

        // integrator peaks at least 200 ms apart: a rising sample opens or
        // raises a peak; it is confirmed once 200 ms pass without a higher one
        if mwi > self.prev_mwi && self.open.is_none_or(|(_, v)| mwi > v) {
            self.open = Some((n, mwi));
        }
        self.prev_mwi = mwi;
        if let Some((at, val)) = self.open
            && n >= at + REFRACTORY
        {
            self.open = None;
            let c = self.describe(at, val);
            if n <= LEARN + REFRACTORY {
                if self.n_pending < MAX_CANDS {
                    self.pending[self.n_pending] = c;
                    self.n_pending += 1;
                }
            } else {
                self.decide(c, &mut on_beat);
            }
        }
        // after learning, catch up on the peaks seen meanwhile
        if n == LEARN + REFRACTORY {
            for k in 0..self.n_pending {
                self.decide(self.pending[k], &mut on_beat);
            }
            self.n_pending = 0;
        }
    }

    /// Slope and beat position for an integrator peak at `at` (all needed
    /// history is still in the ring buffers when the peak is confirmed).
    fn describe(&self, at: usize, val: i64) -> Candidate {
        // the integrator is causal: its window of derivative samples ends at
        // `at`, so its centre is half a window earlier; the causal
        // derivative in turn lags the band-pass by DER_DELAY samples
        let centre_der = at.saturating_sub(INTEGRATOR_LEN / 2);
        let centre_bp = centre_der.saturating_sub(DER_DELAY);
        let lo = centre_der
            .saturating_sub(SLOPE_HALF)
            .max(self.n.saturating_sub(HIST));
        let hi = (centre_der + SLOPE_HALF).min(self.n - 1);
        let mut slope = 0i64;
        for k in lo..=hi {
            slope = slope.max(i64::from(self.der_hist[k % HIST]).abs());
        }
        let (lo, hi) = (
            centre_bp.saturating_sub(R_HALF),
            (centre_bp + R_HALF).min(self.n - 1),
        );
        let lo = lo.max(self.n.saturating_sub(HIST));
        let mut best = (lo, 0i64);
        for k in lo..=hi {
            let v = i64::from(self.bp_hist[k % HIST]).abs();
            if v > best.1 {
                best = (k, v);
            }
        }
        Candidate {
            at,
            val,
            slope,
            r: best.0.saturating_sub(BANDPASS_DELAY),
        }
    }

    fn mean_rr(&self) -> usize {
        let k = self.n_rr.min(8);
        self.rr[..k].iter().sum::<usize>() / k.max(1)
    }

    fn push_rr(&mut self, v: usize) {
        self.rr[self.n_rr % 8] = v;
        self.n_rr += 1;
    }

    fn accept(&mut self, c: Candidate) {
        if let Some(q) = self.last_qrs {
            self.push_rr(c.at - q);
        }
        self.last_qrs = Some(c.at);
        self.last_slope = c.slope;
        self.n_since = 0;
    }

    /// The Pan–Tompkins decision for one confirmed peak.
    fn decide(&mut self, c: Candidate, on_beat: &mut impl FnMut(usize)) {
        // search back for a missed beat when the gap is too long
        if let (Some(q), true) = (self.last_qrs, self.n_rr >= 2)
            && (c.at - q) * 100 > 166 * self.mean_rr()
        {
            let t2 = self.threshold() / 2;
            let mut best: Option<Candidate> = None;
            for s in &self.since[..self.n_since] {
                let ok = s.at > q + REFRACTORY && c.at > s.at + REFRACTORY && s.val > t2;
                if ok && best.is_none_or(|b| s.val > b.val) {
                    best = Some(*s);
                }
            }
            if let Some(b) = best {
                self.spk = (b.val >> 2) + self.spk - (self.spk >> 2);
                self.accept(b);
                on_beat(b.r);
            }
        }
        if c.val >= self.threshold() {
            let t_wave = self
                .last_qrs
                .is_some_and(|q| c.at - q < T_WAVE && 2 * c.slope < self.last_slope);
            if t_wave {
                self.npk = (c.val >> 3) + self.npk - (self.npk >> 3);
                self.remember(c);
                return;
            }
            self.spk = (c.val >> 3) + self.spk - (self.spk >> 3);
            self.accept(c);
            on_beat(c.r);
        } else {
            self.npk = (c.val >> 3) + self.npk - (self.npk >> 3);
            self.remember(c);
        }
    }

    fn remember(&mut self, c: Candidate) {
        if self.n_since < MAX_CANDS {
            self.since[self.n_since] = c;
            self.n_since += 1;
        } else {
            self.since.copy_within(1.., 0);
            self.since[MAX_CANDS - 1] = c;
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    #[test]
    fn operators_match_the_f64_sheaf() {
        use sheaf_filters::lti::Lti;
        use sheaf_filters::realization::StateSpace;
        let mut chain = Lti::butterworth(2, 5.0 / 360.0, true).unwrap();
        chain.extend(Lti::butterworth(2, 15.0 / 360.0, false).unwrap());
        let ss = StateSpace::cascade(&chain).unwrap();
        let x: Vec<f64> = (0..2000)
            .map(|k| ((k * 37 % 101) as f64 - 50.0) * 8.0)
            .collect();
        let reference = sheaf_filters::applications::stream_in_blocks(&ss, &x, 512).unwrap();
        let mut s = Stream::new(&BANDPASS);
        let scale = f64::from(1u32 << SIGNAL_BITS);
        let worst = x
            .iter()
            .zip(&reference)
            .map(|(&u, &r)| (f64::from(s.push((u * scale) as i32)) / scale - r).abs())
            .fold(0.0, f64::max);
        // inputs up to ±400 ADC units; error well under one ADC unit
        assert!(worst < 0.01, "{worst}");
    }

    #[test]
    fn finds_every_beat_of_the_real_excerpts() {
        for (bytes, beats) in [
            (
                &include_bytes!("../../../data/excerpt/100.i16")[..],
                include_str!("../../../data/excerpt/100.beats"),
            ),
            (
                &include_bytes!("../../../data/excerpt/119.i16")[..],
                include_str!("../../../data/excerpt/119.beats"),
            ),
        ] {
            let refs: Vec<usize> = beats
                .lines()
                .filter_map(|l| l.split_whitespace().next()?.parse().ok())
                .collect();
            let mut det = Detector::new();
            let mut found = Vec::new();
            for b in bytes.as_chunks::<2>().0 {
                det.push(i16::from_le_bytes([b[0], b[1]]), |r| found.push(r));
            }
            found.sort_unstable();
            let s = sheaf_filters::qrs::score(&refs, &found, 54);
            // the first beat falls inside the 2 s learning period
            assert!(s.fn_ <= 1 && s.fp == 0, "{s:?}");
        }
    }
}
