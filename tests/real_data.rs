//! The sheaf heartbeat detector on real ECG: 30 s excerpts of MIT-BIH
//! records 100 and 119 (`data/excerpt/`, committed so CI needs no download),
//! clean and with real electrode-motion noise from the NSTDB.

use sheaf_filters::qrs::{detect_qrs, score};

const FS: f64 = 360.0;

fn signal(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f64::from(i16::from_le_bytes([b[0], b[1]])) / 200.0)
        .collect()
}

fn beats(text: &str) -> Vec<usize> {
    text.lines()
        .filter_map(|l| l.split_whitespace().next()?.parse().ok())
        .collect()
}

fn check(x: &[f64], refs: &[usize]) -> (usize, usize) {
    let det = detect_qrs(x, FS).unwrap().beats;
    let s = score(refs, &det, 54);
    (s.fn_, s.fp)
}

fn with_noise(x: &[f64], noise: &[f64], snr_db: f64) -> Vec<f64> {
    // NSTDB convention: S = A²/8 for a peak-to-peak QRS amplitude A
    let amp =
        x.iter().copied().fold(f64::MIN, f64::max) - x.iter().copied().fold(f64::MAX, f64::min);
    let m = noise.iter().sum::<f64>() / noise.len() as f64;
    let n_pow = noise.iter().map(|v| (v - m).powi(2)).sum::<f64>() / noise.len() as f64;
    let k = (amp * amp / 8.0 / (n_pow * 10f64.powf(snr_db / 10.0))).sqrt();
    x.iter().zip(noise).map(|(s, n)| s + k * n).collect()
}

#[test]
fn every_beat_of_record_100_is_found() {
    let x = signal(include_bytes!("../data/excerpt/100.i16"));
    let refs = beats(include_str!("../data/excerpt/100.beats"));
    assert_eq!(refs.len(), 38);
    assert_eq!(check(&x, &refs), (0, 0));
}

#[test]
fn every_beat_of_record_119_is_found_including_ventricular_beats() {
    let x = signal(include_bytes!("../data/excerpt/119.i16"));
    let text = include_str!("../data/excerpt/119.beats");
    let pvcs = text.lines().filter(|l| l.ends_with(" 5")).count();
    assert!(pvcs > 5, "the excerpt contains premature ventricular beats");
    assert_eq!(check(&x, &beats(text)), (0, 0));
}

#[test]
fn real_electrode_motion_noise_at_12_db() {
    let em = signal(include_bytes!("../data/excerpt/em.i16"));
    for (x, b) in [
        (
            include_bytes!("../data/excerpt/100.i16").as_slice(),
            include_str!("../data/excerpt/100.beats"),
        ),
        (
            include_bytes!("../data/excerpt/119.i16").as_slice(),
            include_str!("../data/excerpt/119.beats"),
        ),
    ] {
        let noisy = with_noise(&signal(x), &em, 12.0);
        assert_eq!(check(&noisy, &beats(b)), (0, 0));
    }
}
