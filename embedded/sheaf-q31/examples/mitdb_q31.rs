//! The integer-only streaming detector (what the microcontroller runs) on
//! the whole MIT-BIH Arrhythmia Database, scored like `examples/mitdb.rs`.
//!
//! `../../data/fetch.sh && cargo run --release -p sheaf-q31 --example mitdb_q31`

use sheaf_filters::qrs::{Score, score};
use sheaf_filters::wfdb::{flutter_episodes, read_annotations};
use sheaf_q31::Detector;
use std::path::Path;
use std::time::Instant;

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/mitdb");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .map(|it| {
            it.filter_map(|e| e.ok())
                .filter_map(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .strip_suffix(".atr")
                        .map(str::to_owned)
                })
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    if names.is_empty() {
        eprintln!("run data/fetch.sh first");
        std::process::exit(1);
    }
    let mut total = Score::default();
    let mut worst: Vec<(String, Score)> = Vec::new();
    let mut samples = 0usize;
    let start = Instant::now();
    for name in &names {
        let base = dir.join(name);
        // raw ADC units of lead 0, straight from the format-212 file
        let rec = sheaf_filters::wfdb::Record::read(&base).expect("record");
        let ann = read_annotations(&base).expect("annotations");
        let x: Vec<i16> = rec.signals[0]
            .samples
            .iter()
            .map(|v| (v * 200.0).round() as i16)
            .collect();
        samples += x.len();
        let mut det = Detector::new();
        let mut found = Vec::new();
        for &s in &x {
            det.push(s, |r| found.push(r));
        }
        found.sort_unstable();
        let vf = flutter_episodes(&ann, x.len());
        let keep = |n: &usize| !vf.iter().any(|&(a, b)| (a..b).contains(n));
        let refs: Vec<usize> = ann
            .iter()
            .filter(|a| a.is_beat())
            .map(|a| a.sample)
            .filter(keep)
            .collect();
        let found: Vec<usize> = found.into_iter().filter(keep).collect();
        let s = score(&refs, &found, 54);
        total += s;
        worst.push((name.clone(), s));
    }
    worst.sort_by_key(|(_, s)| std::cmp::Reverse(s.fn_ + s.fp));
    println!("integer-only streaming detector, 48 records (EC57, flutter in 207 not scored)");
    println!(
        "  beats {}, missed {}, false {}: Se {:.2} %, +P {:.2} %",
        total.tp + total.fn_,
        total.fn_,
        total.fp,
        100.0 * total.sensitivity(),
        100.0 * total.ppv()
    );
    println!(
        "  hardest records: {}",
        worst[..5]
            .iter()
            .map(|(n, s)| format!("{n} ({} missed, {} false)", s.fn_, s.fp))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "  {:.1} hours of ECG in {:.1} s on this PC",
        samples as f64 / 360.0 / 3600.0,
        start.elapsed().as_secs_f64()
    );
}
