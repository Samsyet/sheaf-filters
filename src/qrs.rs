//! Heartbeat (QRS complex) detection in the style of Pan & Tompkins (1985),
//! with every filter stage a sheaf, and beat-by-beat scoring against
//! reference annotations as in ANSI/AAMI EC57.
//!
//! Stages: a 5–15 Hz band-pass (one 4th-order sheaf, run zero-phase), a
//! 5-point derivative and a 150 ms moving-window integrator (both FIR
//! sheaves), squaring in between, then adaptive signal/noise thresholds with
//! search-back for missed beats and T-wave rejection.

use crate::Result;
use crate::applications::stream_in_blocks;
use crate::lti::Lti;
use crate::realization::StateSpace;

/// Zero-phase filtering of a long signal through one sheaf: along the line in
/// blocks, then along the reversed line in blocks.
pub fn zero_phase(ss: &StateSpace, x: &[f64]) -> Result<Vec<f64>> {
    let mut y = stream_in_blocks(ss, x, 1 << 14)?;
    y.reverse();
    let mut z = stream_in_blocks(ss, &y, 1 << 14)?;
    z.reverse();
    Ok(z)
}

/// Causal FIR filtering through its sheaf, shifted back by `delay` samples
/// so that a symmetric (or antisymmetric) FIR is centred.
fn fir_centred(taps: &[f64], x: &[f64], delay: usize) -> Result<Vec<f64>> {
    let ss = StateSpace::direct_form_ii(&Lti::fir(taps)?);
    let mut y = stream_in_blocks(&ss, x, 1 << 14)?;
    y.drain(..delay.min(y.len()));
    y.extend(std::iter::repeat_n(0.0, delay.min(x.len())));
    Ok(y)
}

/// Intermediate signals of the detector, for plotting.
#[derive(Debug, Clone)]
pub struct QrsTrace {
    /// Band-passed ECG.
    pub bandpassed: Vec<f64>,
    /// Moving-window integral of the squared derivative.
    pub integrated: Vec<f64>,
    /// Detected R-peak sample indices.
    pub beats: Vec<usize>,
}

/// Detects QRS complexes in one ECG lead sampled at `fs` Hz.
pub fn detect_qrs(x: &[f64], fs: f64) -> Result<QrsTrace> {
    let ms = |t: f64| (t * fs / 1000.0).round() as usize;
    // 1. band-pass 5–15 Hz: one sheaf for the whole chain, zero-phase
    let mut chain = Lti::butterworth(2, 5.0 / fs, true)?;
    chain.extend(Lti::butterworth(2, 15.0 / fs, false)?);
    let bp = zero_phase(&StateSpace::cascade(&chain)?, x)?;
    // 2. five-point derivative, centred
    let der = fir_centred(&[0.125, 0.25, 0.0, -0.25, -0.125], &bp, 2)?;
    // 3. squaring, 4. moving-window integration over 150 ms, centred
    let sq: Vec<f64> = der.iter().map(|v| v * v).collect();
    let w = ms(150.0).max(1);
    let mwi = fir_centred(&vec![1.0 / w as f64; w], &sq, (w - 1) / 2)?;

    // candidate peaks of the integrated signal, at least 200 ms apart
    let refractory = ms(200.0);
    let mut cands: Vec<usize> = Vec::new();
    for n in 1..mwi.len().saturating_sub(1) {
        if mwi[n] > mwi[n - 1] && mwi[n] >= mwi[n + 1] {
            match cands.last() {
                Some(&p) if n - p < refractory => {
                    if mwi[n] > mwi[p] {
                        *cands.last_mut().expect("non-empty") = n;
                    }
                }
                _ => cands.push(n),
            }
        }
    }

    // adaptive thresholds, learnt over the first two seconds
    let learn = &mwi[..ms(2000.0).min(mwi.len())];
    let mut spk = learn.iter().copied().fold(0.0, f64::max) / 3.0;
    let mut npk = learn.iter().sum::<f64>() / learn.len().max(1) as f64 / 2.0;
    let thr = |s: f64, n: f64| n + 0.25 * (s - n);

    // the steepest band-passed slope near a peak, for T-wave rejection
    let slope = |p: usize| {
        let (a, b) = (p.saturating_sub(ms(75.0)), (p + ms(75.0)).min(der.len()));
        der[a..b].iter().fold(0.0f64, |m, v| m.max(v.abs()))
    };
    let mut qrs: Vec<usize> = Vec::new();
    let mut last_slope = 0.0;
    let mut rr: Vec<usize> = Vec::new();
    let mut last_cand = 0usize; // index into cands after the last QRS
    for (ci, &p) in cands.iter().enumerate() {
        // search back for a missed beat when the gap is too long
        if let (Some(&q), true) = (qrs.last(), rr.len() >= 2) {
            let mean_rr = rr.iter().sum::<usize>() as f64 / rr.len() as f64;
            if (p - q) as f64 > 1.66 * mean_rr {
                let t2 = 0.5 * thr(spk, npk);
                let best = cands[last_cand..ci]
                    .iter()
                    .copied()
                    .filter(|&c| c > q + refractory && p > c + refractory && mwi[c] > t2)
                    .max_by(|&a, &b| mwi[a].total_cmp(&mwi[b]));
                if let Some(c) = best {
                    spk = 0.25 * mwi[c] + 0.75 * spk;
                    rr.push(c - q);
                    if rr.len() > 8 {
                        rr.remove(0);
                    }
                    qrs.push(c);
                    last_slope = slope(c);
                    last_cand = ci;
                }
            }
        }
        let v = mwi[p];
        if v >= thr(spk, npk) {
            let s = slope(p);
            let t_wave = qrs
                .last()
                .is_some_and(|&q| p - q < ms(360.0) && s < 0.5 * last_slope);
            if t_wave {
                npk = 0.125 * v + 0.875 * npk;
                continue;
            }
            if let Some(&q) = qrs.last() {
                rr.push(p - q);
                if rr.len() > 8 {
                    rr.remove(0);
                }
            }
            spk = 0.125 * v + 0.875 * spk;
            qrs.push(p);
            last_slope = s;
            last_cand = ci + 1;
        } else {
            npk = 0.125 * v + 0.875 * npk;
        }
    }

    // place each beat on the largest band-passed deflection nearby
    let half = ms(100.0);
    let beats = qrs
        .iter()
        .map(|&p| {
            let (a, b) = (p.saturating_sub(half), (p + half).min(bp.len()));
            (a..b)
                .max_by(|&i, &j| bp[i].abs().total_cmp(&bp[j].abs()))
                .unwrap_or(p)
        })
        .collect();
    Ok(QrsTrace {
        bandpassed: bp,
        integrated: mwi,
        beats,
    })
}

/// Beat-by-beat agreement between detections and reference beats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Score {
    /// Reference beats that were detected.
    pub tp: usize,
    /// Reference beats that were missed.
    pub fn_: usize,
    /// Detections with no reference beat.
    pub fp: usize,
}

impl Score {
    /// Sensitivity `TP / (TP + FN)`.
    pub fn sensitivity(&self) -> f64 {
        self.tp as f64 / (self.tp + self.fn_).max(1) as f64
    }

    /// Positive predictivity `TP / (TP + FP)`.
    pub fn ppv(&self) -> f64 {
        self.tp as f64 / (self.tp + self.fp).max(1) as f64
    }
}

impl std::ops::AddAssign for Score {
    fn add_assign(&mut self, o: Self) {
        self.tp += o.tp;
        self.fn_ += o.fn_;
        self.fp += o.fp;
    }
}

/// Matches detections to reference beats one-to-one within `tolerance`
/// samples (EC57 uses 150 ms), nearest first.
pub fn score(reference: &[usize], detected: &[usize], tolerance: usize) -> Score {
    let (mut i, mut j) = (0, 0);
    let mut s = Score::default();
    while i < reference.len() && j < detected.len() {
        let (r, d) = (reference[i], detected[j]);
        if d + tolerance < r {
            s.fp += 1;
            j += 1;
        } else if r + tolerance < d {
            s.fn_ += 1;
            i += 1;
        } else {
            // within tolerance: if the next detection is closer to this
            // reference, this detection is the false one
            let closer_next = detected
                .get(j + 1)
                .is_some_and(|&d2| d2.abs_diff(r) < d.abs_diff(r));
            if closer_next {
                s.fp += 1;
                j += 1;
            } else {
                s.tp += 1;
                i += 1;
                j += 1;
            }
        }
    }
    s.fn_ += reference.len() - i;
    s.fp += detected.len() - j;
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::applications::synthetic_ecg;

    #[test]
    fn scoring_counts() {
        let s = score(&[100, 400, 700, 1000], &[102, 390, 395, 1300], 54);
        assert_eq!(
            s,
            Score {
                tp: 2,
                fn_: 2,
                fp: 2
            }
        );
    }

    #[test]
    fn finds_every_synthetic_beat() {
        let fs = 360.0;
        let (clean, rec) = synthetic_ecg(fs, 20.0, 60.0, 4);
        // reference R peaks: the largest samples of the clean signal, 0.3 s apart
        let mut refs: Vec<usize> = Vec::new();
        for n in 1..clean.len() - 1 {
            if clean[n] > 0.6 && clean[n] >= clean[n - 1] && clean[n] > clean[n + 1] {
                refs.push(n);
            }
        }
        let t = detect_qrs(&rec, fs).unwrap();
        let s = score(&refs, &t.beats, 54);
        assert!(!refs.is_empty());
        assert_eq!(
            (s.fn_, s.fp),
            (0, 0),
            "{s:?} refs {} beats {}",
            refs.len(),
            t.beats.len()
        );
    }
}
