//! Everyday filtering jobs through sheaf filters: ECG clean-up and keypad
//! tone decoding. Both signals are synthetic, so the answers can be checked.
//!
//! `cargo run --release --example real_world`

use sheaf_filters::applications::{clean_ecg, dtmf_decode, dtmf_signal, ecg_chain, synthetic_ecg};
use sheaf_filters::plot::{Mark, Panel, Series, save_svg};
use sheaf_filters::{Complex, StateSpace, TopologicalFilter};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ---- ECG ----
    let (fs, hum) = (500.0, 50.0);
    let (clean, rec) = synthetic_ecg(fs, 10.0, hum, 3);
    let chain = ecg_chain(fs, hum)?;
    let ss = StateSpace::cascade(&chain)?;
    println!(
        "ECG clean-up chain: {} sections, one sheaf with stalk dimension {}",
        chain.len(),
        ss.order() + 1
    );

    // the whole chain as one sheaf == the sections applied one after another
    let one_pass = TopologicalFilter::from_state_space(Complex::line(rec.len()), &ss)?
        .run_on_line(&rec, &nalgebra::DVector::zeros(ss.order()))?
        .1;
    let mut seq = rec.clone();
    for s in &chain {
        seq = s.filter(&seq);
    }
    let d = one_pass
        .iter()
        .zip(&seq)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("  max |one sheaf - sections in turn| = {d:.1e}");

    let out = clean_ecg(&rec, fs, hum)?;
    let mean = clean.iter().sum::<f64>() / clean.len() as f64;
    let rms = |v: &[f64]| {
        let m = &v[1000..v.len() - 1000];
        (m.iter().map(|x| x * x).sum::<f64>() / m.len() as f64).sqrt()
    };
    let err = |v: &[f64]| {
        rms(&v
            .iter()
            .zip(&clean)
            .map(|(a, b)| a - (b - mean))
            .collect::<Vec<_>>())
    };
    println!(
        "  rms error vs clean ECG: recorded {:.3} mV, cleaned {:.3} mV",
        err(&rec),
        err(&out)
    );

    let window = |v: &[f64]| {
        (1500..3000)
            .map(|k| (k as f64 / fs, v[k]))
            .collect::<Vec<_>>()
    };
    let truth: Vec<f64> = clean.iter().map(|v| v - mean).collect();
    save_svg(
        "figures/ecg.svg",
        (900, 420),
        &[Panel {
            title: "ECG: baseline wander, 50 Hz hum and noise removed by one sheaf".into(),
            x_label: "time (s)".into(),
            y_label: "mV".into(),
            series: vec![
                Series::new("recorded", window(&rec), Mark::Line),
                Series::new(
                    "cleaned by the sheaf (zero-phase)",
                    window(&out),
                    Mark::Line,
                ),
                Series::new("clean ECG (ground truth)", window(&truth), Mark::Line),
            ],
        }],
    )?;
    println!("  wrote figures/ecg.svg");

    // ---- DTMF ----
    let fs = 8000.0;
    println!("\nKeypad tones, 8 band-pass sheaves:");
    for (keys, snr) in [
        ("0123456789", 20.0),
        ("*#ABCD", 10.0),
        ("8005550199", 3.0),
        ("911", 0.0),
    ] {
        let x = dtmf_signal(keys, fs, snr, 1)?;
        let got = dtmf_decode(&x, fs)?.keys;
        println!(
            "  sent {keys:<12} SNR {snr:>4} dB  decoded {got:<12} {}",
            if got == keys { "ok" } else { "MISMATCH" }
        );
    }
    Ok(())
}
