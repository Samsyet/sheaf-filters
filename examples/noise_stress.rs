//! Noise stress test in the manner of the MIT-BIH Noise Stress Test Database:
//! real electrode-motion noise (the hardest kind for beat detectors) is added
//! to records 118 and 119 at falling signal-to-noise ratios, and the sheaf
//! heartbeat detector is scored against the reference beats.
//!
//! SNR as in the NSTDB: signal power `S = A²/8` with `A` the median
//! peak-to-peak QRS amplitude, noise power `N` the mean square of the
//! (mean-removed) noise. Unlike the published NSTDB records, which alternate
//! two-minute clean and noisy segments after the first five minutes, noise is
//! added to the whole record.
//!
//! Also writes `figures/real_ecg.svg`: real baseline-wander and muscle noise
//! on record 100, cleaned by one sheaf, with detected and reference beats.
//!
//! Needs the data: `data/fetch.sh`, then
//! `cargo run --release --example noise_stress`.

use sheaf_filters::applications::ecg_chain;
use sheaf_filters::plot::{Mark, Panel, Series, save_svg};
use sheaf_filters::qrs::{detect_qrs, score, zero_phase};
use sheaf_filters::realization::StateSpace;
use sheaf_filters::wfdb::{Annotation, Record, read_annotations};
use std::path::Path;

fn load(dir: &Path, name: &str) -> (Record, Vec<Annotation>) {
    let base = dir.join(name);
    let rec = Record::read(&base).unwrap_or_else(|e| {
        eprintln!("{e}\nrun data/fetch.sh first");
        std::process::exit(1)
    });
    let ann = read_annotations(&base).unwrap_or_default();
    (rec, ann)
}

/// Median peak-to-peak amplitude within ±50 ms of each reference beat.
fn qrs_amplitude(x: &[f64], beats: &[usize], fs: f64) -> f64 {
    let h = (0.05 * fs) as usize;
    let mut a: Vec<f64> = beats
        .iter()
        .filter(|&&b| b >= h && b + h < x.len())
        .map(|&b| {
            let w = &x[b - h..b + h];
            w.iter().copied().fold(f64::MIN, f64::max) - w.iter().copied().fold(f64::MAX, f64::min)
        })
        .collect();
    a.sort_by(f64::total_cmp);
    a[a.len() / 2]
}

/// Scales `noise` so that adding it to `x` gives the requested SNR.
fn noise_scale(amplitude: f64, noise: &[f64], snr_db: f64) -> f64 {
    let m = noise.iter().sum::<f64>() / noise.len() as f64;
    let n_pow = noise.iter().map(|v| (v - m).powi(2)).sum::<f64>() / noise.len() as f64;
    let s_pow = amplitude * amplitude / 8.0;
    (s_pow / (n_pow * 10f64.powf(snr_db / 10.0))).sqrt()
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let (em, _) = load(&root.join("nstdb"), "em");
    let em = &em.signals[0].samples;
    println!("electrode-motion noise added to the whole record (beats scored within 150 ms)\n");
    println!("record   SNR (dB)   beats     FN     FP   Se (%)  +P (%)");
    for name in ["118", "119"] {
        let (rec, ann) = load(&root.join("mitdb"), name);
        let (x, fs) = (&rec.signals[0].samples, rec.fs);
        let refs: Vec<usize> = ann
            .iter()
            .filter(|a| a.is_beat())
            .map(|a| a.sample)
            .collect();
        let amp = qrs_amplitude(x, &refs, fs);
        for snr in [f64::INFINITY, 24.0, 18.0, 12.0, 6.0, 0.0, -6.0] {
            let k = if snr.is_finite() {
                noise_scale(amp, em, snr)
            } else {
                0.0
            };
            let noisy: Vec<f64> = x.iter().zip(em).map(|(s, n)| s + k * n).collect();
            let det = detect_qrs(&noisy, fs).expect("detector runs").beats;
            let s = score(&refs, &det, (0.150 * fs).round() as usize);
            let label = if snr.is_finite() {
                format!("{snr:>4.0}")
            } else {
                "clean".into()
            };
            println!(
                "{name:<6}{label:>11}{:>8}{:>7}{:>7}{:>9.2}{:>8.2}",
                refs.len(),
                s.fn_,
                s.fp,
                100.0 * s.sensitivity(),
                100.0 * s.ppv()
            );
        }
    }

    // figure: record 100 with real baseline wander + muscle noise at 6 dB
    let (rec, ann) = load(&root.join("mitdb"), "100");
    let (bw, _) = load(&root.join("nstdb"), "bw");
    let (ma, _) = load(&root.join("nstdb"), "ma");
    let (x, fs) = (&rec.signals[0].samples, rec.fs);
    let refs: Vec<usize> = ann
        .iter()
        .filter(|a| a.is_beat())
        .map(|a| a.sample)
        .collect();
    let amp = qrs_amplitude(x, &refs, fs);
    let mix: Vec<f64> = bw.signals[0]
        .samples
        .iter()
        .zip(&ma.signals[0].samples)
        .map(|(b, m)| b + m)
        .collect();
    let k = noise_scale(amp, &mix, 6.0);
    let noisy: Vec<f64> = x.iter().zip(&mix).map(|(s, n)| s + k * n).collect();
    let ss = StateSpace::cascade(&ecg_chain(fs, 60.0).expect("chain")).expect("cascade");
    let cleaned = zero_phase(&ss, &noisy).expect("filter");
    let reference = zero_phase(&ss, x).expect("filter");
    let det = detect_qrs(&noisy, fs).expect("detector runs").beats;
    let s = score(&refs, &det, (0.150 * fs).round() as usize);
    println!(
        "\nrecord 100 + real baseline wander and muscle noise at 6 dB: {} of {} beats found, {} false",
        s.tp,
        refs.len(),
        s.fp
    );
    let (a, b) = ((300.0 * fs) as usize, (306.0 * fs) as usize);
    let t = |n: usize| n as f64 / fs;
    let pts = |v: &[f64]| (a..b).map(|n| (t(n), v[n])).collect::<Vec<_>>();
    let at = |v: &[usize], y: f64| {
        v.iter()
            .filter(|&&n| (a..b).contains(&n))
            .map(|&n| (t(n), y))
            .collect::<Vec<_>>()
    };
    save_svg(
        concat!(env!("CARGO_MANIFEST_DIR"), "/figures/real_ecg.svg"),
        (1000, 640),
        &[
            Panel {
                title: "MIT-BIH record 100 with real baseline wander and muscle noise (NSTDB) at 6 dB SNR".into(),
                x_label: String::new(),
                y_label: "mV".into(),
                series: vec![
                    Series::new("recorded + real noise", pts(&noisy), Mark::Line),
                    Series::new("cardiologist beat labels", at(&refs, -1.15), Mark::Dots),
                ],
            },
            Panel {
                title: "Cleaned by one sheaf (zero-phase), with the beats the sheaf detector found".into(),
                x_label: "time (s)".into(),
                y_label: "mV".into(),
                series: vec![
                    Series::new("cleaned", pts(&cleaned), Mark::Line),
                    Series::new("same chain on the record without added noise", pts(&reference), Mark::Line),
                    Series::new("detected beats", at(&det, -0.45), Mark::Dots),
                ],
            },
        ],
    )
    .expect("write figure");
    println!("wrote figures/real_ecg.svg");
}
