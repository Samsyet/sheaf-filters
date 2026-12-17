//! Everyday filtering jobs, done with sheaf filters.
//!
//! Nothing here is special to sheaves; that is the point. Standard designs
//! (Butterworth, RBJ biquads, cascades of them) become state-space sheaves
//! on a line complex, and the jobs DSP engineers actually do run through
//! the same section-extension code that the paper's construction uses:
//!
//! * [`clean_ecg`]: remove baseline wander, mains hum and muscle noise from an
//!   electrocardiogram (high-pass → notch → low-pass, zero-phase).
//! * [`dtmf_decode`]: decode telephone keypad tones with a bank of eight
//!   band-pass sheaves.
//! * [`stream_in_blocks`]: filter long recordings block by block, gluing the
//!   local sections at the block boundaries.
//!
//! The ECG and the keypad recording are **synthetic** (generated here, with
//! known ground truth), so the results can be checked exactly.

use crate::lti::Biquad;
use crate::prng::SplitMix64;
use crate::{Complex, Error, Lti, Result, StateSpace, TopologicalFilter};
use nalgebra::DVector;
use std::f64::consts::PI;

/// Filters a long signal in blocks of `block` samples.
///
/// Each block is a section on its own short line; the value the last stalk
/// of a block restricts to on the (absent) next edge becomes the initial
/// condition of the next block. Gluing these local sections reproduces the
/// global section of the whole line, with memory bounded by the block size.
pub fn stream_in_blocks(ss: &StateSpace, u: &[f64], block: usize) -> Result<Vec<f64>> {
    let block = block.max(2);
    let full = TopologicalFilter::from_state_space(Complex::line(block), ss)?;
    let mut init = DVector::zeros(ss.order());
    let mut y = Vec::with_capacity(u.len());
    let mut pos = 0;
    while pos < u.len() {
        let len = (u.len() - pos).min(block);
        if len < 2 {
            // a single trailing sample: read it straight off its stalk
            y.push(ss.c.dot(&init) + ss.d * u[pos]);
            break;
        }
        let part;
        let f = if len == block {
            &full
        } else {
            part = TopologicalFilter::from_state_space(Complex::line(len), ss)?;
            &part
        };
        let (c, yb) = f.run_on_line(&u[pos..pos + len], &init)?;
        let last = f.sheaf().split(&c).pop().expect("non-empty block");
        init = f.sheaf().tail_map(0) * last;
        y.extend(yb);
        pos += len;
    }
    Ok(y)
}

/// A synthetic electrocardiogram: `(clean, recorded)` in millivolts.
///
/// Each beat is a sum of Gaussian bumps for the P, Q, R, S and T waves
/// (after McSharry et al., 2003), with a slightly irregular heart rate near
/// 72 bpm. The "recording" adds breathing-driven baseline wander, mains hum
/// at `hum_hz` (50 Hz in India and Europe, 60 Hz in the Americas) and
/// broadband muscle noise.
pub fn synthetic_ecg(fs: f64, seconds: f64, hum_hz: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let n = (fs * seconds) as usize;
    let mut rng = SplitMix64::new(seed);
    let mut beats = Vec::new();
    let mut t = 0.35;
    while t < seconds + 1.0 {
        beats.push(t);
        t += 0.83 * (1.0 + 0.05 * rng.gaussian());
    }
    // (offset from R in s, amplitude in mV, width in s)
    const WAVES: [(f64, f64, f64); 5] = [
        (-0.20, 0.15, 0.025),
        (-0.035, -0.12, 0.010),
        (0.0, 1.20, 0.011),
        (0.035, -0.25, 0.011),
        (0.28, 0.30, 0.050),
    ];
    let clean: Vec<f64> = (0..n)
        .map(|k| {
            let t = k as f64 / fs;
            beats
                .iter()
                .filter(|&&b| (t - b).abs() < 0.6)
                .map(|&b| {
                    WAVES
                        .iter()
                        .map(|&(o, a, w)| a * (-((t - b - o) / w).powi(2) / 2.0).exp())
                        .sum::<f64>()
                })
                .sum()
        })
        .collect();
    let recorded = clean
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let t = k as f64 / fs;
            v + 0.35 * (2.0 * PI * 0.25 * t).sin()
                + 0.15 * (2.0 * PI * 0.07 * t + 1.0).sin()
                + 0.12 * (2.0 * PI * hum_hz * t).sin()
                + 0.03 * rng.gaussian()
        })
        .collect();
    (clean, recorded)
}

/// The standard ECG clean-up chain at sample rate `fs`: 2nd-order
/// Butterworth high-pass at 0.5 Hz (baseline wander), a notch at the mains
/// frequency, and a 4th-order Butterworth low-pass at 40 Hz (muscle noise).
pub fn ecg_chain(fs: f64, hum_hz: f64) -> Result<Vec<Lti>> {
    let mut s = Lti::butterworth(2, 0.5 / fs, true)?;
    s.push(Lti::biquad(Biquad::Notch, hum_hz / fs, 20.0)?);
    s.extend(Lti::butterworth(4, 40.0 / fs, false)?);
    Ok(s)
}

/// Cleans a recorded ECG with the whole [`ecg_chain`] as **one** sheaf on the
/// line of samples, run zero-phase so the QRS complexes are not delayed.
pub fn clean_ecg(recorded: &[f64], fs: f64, hum_hz: f64) -> Result<Vec<f64>> {
    let ss = StateSpace::cascade(&ecg_chain(fs, hum_hz)?)?;
    TopologicalFilter::from_state_space(Complex::line(recorded.len()), &ss)?
        .run_zero_phase(recorded)
}

/// DTMF row frequencies (Hz).
pub const DTMF_ROWS: [f64; 4] = [697.0, 770.0, 852.0, 941.0];
/// DTMF column frequencies (Hz).
pub const DTMF_COLS: [f64; 4] = [1209.0, 1336.0, 1477.0, 1633.0];
const KEYS: [[char; 4]; 4] = [
    ['1', '2', '3', 'A'],
    ['4', '5', '6', 'B'],
    ['7', '8', '9', 'C'],
    ['*', '0', '#', 'D'],
];

fn key_pos(c: char) -> Option<(usize, usize)> {
    (0..4).find_map(|r| KEYS[r].iter().position(|&k| k == c).map(|col| (r, col)))
}

/// A keypad recording: each key a 70 ms tone pair followed by 50 ms of
/// silence, plus white noise at the given signal-to-noise ratio (dB).
pub fn dtmf_signal(keys: &str, fs: f64, snr_db: f64, seed: u64) -> Result<Vec<f64>> {
    let tone = (0.07 * fs) as usize;
    let gap = (0.05 * fs) as usize;
    let mut out = vec![0.0; gap];
    for ch in keys.chars() {
        let (r, c) =
            key_pos(ch).ok_or_else(|| Error::Invalid(format!("'{ch}' is not a keypad key")))?;
        for k in 0..tone {
            let t = k as f64 / fs;
            out.push(
                0.5 * (2.0 * PI * DTMF_ROWS[r] * t).sin()
                    + 0.5 * (2.0 * PI * DTMF_COLS[c] * t).sin(),
            );
        }
        out.extend(std::iter::repeat_n(0.0, gap));
    }
    // a tone pair has power 0.25
    let sigma = (0.25 / 10f64.powf(snr_db / 10.0)).sqrt();
    let mut rng = SplitMix64::new(seed);
    for v in &mut out {
        *v += sigma * rng.gaussian();
    }
    Ok(out)
}

/// What [`dtmf_decode`] heard.
#[derive(Debug, Clone)]
pub struct DtmfResult {
    /// The decoded keys.
    pub keys: String,
    /// Mean output power of each of the 8 band-pass sheaves (rows then
    /// columns) in each 10 ms frame: `energies[band][frame]`.
    pub energies: Vec<Vec<f64>>,
}

/// Decodes keypad tones with eight band-pass sheaves (RBJ, Q = 25), one per
/// DTMF frequency, each run over the whole recording's line complex.
///
/// A 10 ms frame votes for a key when one row band and one column band each
/// clearly beat the others in their group and together carry most of the
/// frame's power; a key is emitted after two agreeing frames, once per press.
pub fn dtmf_decode(x: &[f64], fs: f64) -> Result<DtmfResult> {
    let frame = (0.01 * fs) as usize;
    let frames = x.len() / frame;
    let mut energies = Vec::with_capacity(8);
    for &f in DTMF_ROWS.iter().chain(&DTMF_COLS) {
        let bp = Lti::biquad(Biquad::Bandpass, f / fs, 25.0)?;
        let ss = StateSpace::direct_form_ii(&bp);
        let y = stream_in_blocks(&ss, x, 4096)?;
        energies.push(
            (0..frames)
                .map(|k| {
                    y[k * frame..(k + 1) * frame]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                        / frame as f64
                })
                .collect::<Vec<f64>>(),
        );
    }
    let best = |group: &[Vec<f64>], k: usize| {
        let mut idx: Vec<usize> = (0..4).collect();
        idx.sort_by(|&a, &b| group[b][k].total_cmp(&group[a][k]));
        (idx[0], group[idx[0]][k], group[idx[1]][k])
    };
    let mut keys = String::new();
    let (mut last, mut run, mut emitted) = (None, 0, false);
    for k in 0..frames {
        let power = x[k * frame..(k + 1) * frame]
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            / frame as f64;
        let (r, re, r2) = best(&energies[..4], k);
        let (c, ce, c2) = best(&energies[4..], k);
        let vote = (re > 4.0 * r2 && ce > 4.0 * c2 && re + ce > 0.35 * power).then_some(KEYS[r][c]);
        if vote.is_some() && vote == last {
            run += 1;
        } else {
            run = 1;
            emitted = false;
        }
        if let Some(key) = vote
            && run >= 2
            && !emitted
        {
            keys.push(key);
            emitted = true;
        }
        last = vote;
    }
    Ok(DtmfResult { keys, energies })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_streaming_glues_into_the_global_section() {
        let sos = Lti::butterworth(5, 0.08, false).unwrap();
        let ss = StateSpace::cascade(&sos).unwrap();
        let mut rng = SplitMix64::new(9);
        let u: Vec<f64> = (0..1001).map(|_| rng.gaussian()).collect();
        let whole = ss.simulate_from_rest(&u);
        for block in [2, 3, 64, 500, 2000] {
            let y = stream_in_blocks(&ss, &u, block).unwrap();
            let err = y
                .iter()
                .zip(&whole)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-10, "block {block}: {err}");
        }
    }

    #[test]
    fn ecg_cleaning_recovers_the_waveform() {
        let fs = 500.0;
        let (clean, rec) = synthetic_ecg(fs, 10.0, 50.0, 3);
        let out = clean_ecg(&rec, fs, 50.0).unwrap();
        // ignore the filter's start-up and wind-down transients at the ends
        let rms = |a: &[f64]| {
            let m = &a[1000..a.len() - 1000];
            (m.iter().map(|v| v * v).sum::<f64>() / m.len() as f64).sqrt()
        };
        // a high-pass removes the waveform's own mean too, so compare
        // against the clean ECG with its mean taken out
        let mean = clean.iter().sum::<f64>() / clean.len() as f64;
        let before: Vec<f64> = rec
            .iter()
            .zip(&clean)
            .map(|(a, b)| a - (b - mean))
            .collect();
        let after: Vec<f64> = out
            .iter()
            .zip(&clean)
            .map(|(a, b)| a - (b - mean))
            .collect();
        eprintln!(
            "rms error before {:.4}, after {:.4}",
            rms(&before),
            rms(&after)
        );
        assert!(
            rms(&after) < 0.25 * rms(&before),
            "{} vs {}",
            rms(&after),
            rms(&before)
        );
    }

    #[test]
    fn dtmf_round_trip() {
        let fs = 8000.0;
        for (keys, snr) in [("0123456789", 20.0), ("*#ABCD", 10.0), ("911", 3.0)] {
            let x = dtmf_signal(keys, fs, snr, 1).unwrap();
            assert_eq!(dtmf_decode(&x, fs).unwrap().keys, keys, "snr {snr}");
        }
    }
}
