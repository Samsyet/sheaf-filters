//! Heartbeat detection on the MIT-BIH Arrhythmia Database, scored beat by
//! beat against the cardiologists' annotations (ANSI/AAMI EC57, 150 ms).
//! Every filter stage of the detector is a sheaf (see `src/qrs.rs`).
//!
//! Needs the data: `data/fetch.sh`, then
//! `cargo run --release --example mitdb`.

use sheaf_filters::qrs::{Score, detect_qrs, score};
use sheaf_filters::wfdb::{Record, flutter_episodes, read_annotations};
use std::path::Path;
use std::time::Instant;

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mitdb");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .map(|it| {
            it.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter_map(|f| f.strip_suffix(".atr").map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    if names.is_empty() {
        eprintln!("no records in {}; run data/fetch.sh first", dir.display());
        std::process::exit(1);
    }
    println!("record   beats      TP    FN    FP   Se (%)  +P (%)");
    let mut total = Score::default();
    let mut samples = 0usize;
    let mut excluded: Vec<(String, usize)> = Vec::new();
    let start = Instant::now();
    for name in &names {
        let base = dir.join(name);
        let (rec, ann) = match (Record::read(&base), read_annotations(&base)) {
            (Ok(r), Ok(a)) => (r, a),
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("{name}: skipped ({e})");
                continue;
            }
        };
        let x = &rec.signals[0].samples;
        samples += x.len();
        // EC57: ventricular flutter/fibrillation episodes are not scored
        let vf = flutter_episodes(&ann, x.len());
        let keep = |n: &usize| !vf.iter().any(|&(a, b)| (a..b).contains(n));
        let refs: Vec<usize> = ann
            .iter()
            .filter(|a| a.is_beat())
            .map(|a| a.sample)
            .filter(keep)
            .collect();
        let det: Vec<usize> = detect_qrs(x, rec.fs)
            .expect("detector runs")
            .beats
            .into_iter()
            .filter(keep)
            .collect();
        if !vf.is_empty() {
            excluded.push((name.clone(), vf.iter().map(|(a, b)| b - a).sum::<usize>()));
        }
        let s = score(&refs, &det, (0.150 * rec.fs).round() as usize);
        total += s;
        println!(
            "{name:<6}{:>8}{:>8}{:>6}{:>6}{:>9.2}{:>8.2}",
            refs.len(),
            s.tp,
            s.fn_,
            s.fp,
            100.0 * s.sensitivity(),
            100.0 * s.ppv()
        );
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "total {:>8}{:>8}{:>6}{:>6}{:>9.2}{:>8.2}",
        total.tp + total.fn_,
        total.tp,
        total.fn_,
        total.fp,
        100.0 * total.sensitivity(),
        100.0 * total.ppv()
    );
    for (name, n) in &excluded {
        println!(
            "record {name}: {:.0} s of ventricular flutter not scored (EC57)",
            *n as f64 / 360.0
        );
    }
    println!(
        "\n{} records, {:.1} hours of ECG processed in {secs:.1} s",
        names.len(),
        samples as f64 / 360.0 / 3600.0
    );
}
