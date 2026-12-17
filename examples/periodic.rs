//! Filters on a cycle complex: periodic steady states as global sections,
//! and resonance as a failure of gluing round the loop.
//!
//! `cargo run --release --example periodic`

use sheaf_filters::periodic::{cycle_filter, has_unique_periodic_response, periodic_response};
use sheaf_filters::plot::{Mark, Panel, Series, save_svg};
use sheaf_filters::{Lti, StateSpace};
use std::f64::consts::PI;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f = Lti::new(&[0.1, 0.0, -0.1], &[1.0, -1.6, 0.81])?; // resonant band-pass
    let ss = StateSpace::direct_form_ii(&f);
    let p = 48;
    let tf = cycle_filter(&ss, p)?;
    let (h0, h1) = tf.sheaf().cohomology();
    println!(
        "state sheaf on the cycle C_{p}: dim H0 = {h0}, dim H1 = {h1}, Euler characteristic = {}",
        h0 as i64 - h1 as i64
    );

    let mut measured = Vec::new();
    let mut worst = 0.0f64;
    for k in 0..=p / 2 {
        let w = 2.0 * PI * k as f64 / p as f64;
        let u: Vec<f64> = (0..p).map(|t| (w * t as f64).cos()).collect();
        let g = periodic_response(&ss, &u)?;
        assert_eq!(g.nullity, 0, "unique periodic section expected");
        // read amplitude and phase off the section with one DFT bin
        let (mut re, mut im) = (0.0, 0.0);
        for (t, y) in g.outputs.iter().enumerate() {
            re += y * (w * t as f64).cos();
            im -= y * (w * t as f64).sin();
        }
        let norm = if k == 0 || 2 * k == p {
            p as f64
        } else {
            p as f64 / 2.0
        };
        let gain = (re * re + im * im).sqrt() / norm;
        worst = worst.max((gain - f.frequency_response(w).norm()).abs());
        measured.push((w / PI, gain));
    }
    println!("max | gain read off the periodic sections - |H(e^jw)| | = {worst:.1e}");

    // resonance: poles exactly on e^{±2πi/8}
    let th = 2.0 * PI / 8.0;
    let osc = StateSpace::direct_form_ii(&Lti::new(&[1.0], &[1.0, -2.0 * th.cos(), 1.0])?);
    println!("\nundamped oscillator with period 8:");
    for q in [7usize, 8, 9, 16] {
        let zero = periodic_response(&osc, &vec![0.0; q])?;
        let u: Vec<f64> = (0..q).map(|t| (th * t as f64).cos()).collect();
        let driven = periodic_response(&osc, &u)?;
        println!(
            "  loop of length {q:>2}: unique response = {:<5}  free oscillations (nullity, zero input) = {}  drive at own frequency solvable = {}",
            has_unique_periodic_response(&osc, q),
            zero.nullity,
            driven.residual < 1e-9
        );
    }

    let curve: Vec<(f64, f64)> = (0..=400)
        .map(|i| {
            let w = PI * i as f64 / 400.0;
            (w / PI, f.frequency_response(w).norm())
        })
        .collect();
    save_svg(
        "figures/periodic.svg",
        (900, 400),
        &[Panel {
            title: format!("Gain read off global sections on the cycle C_{p} vs |H(e^jw)|"),
            x_label: "frequency (× π rad/sample)".into(),
            y_label: "gain".into(),
            series: vec![
                Series::new("|H(e^jw)| from the transfer function", curve, Mark::Line),
                Series::new("periodic sections on C_48", measured, Mark::Dots),
            ],
        }],
    )?;
    println!("\nwrote figures/periodic.svg");
    Ok(())
}
