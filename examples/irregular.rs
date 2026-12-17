//! A continuous-time Butterworth low-pass applied to irregularly sampled
//! (event-driven) data, with a different restriction map on every edge.
//!
//! `cargo run --release --example irregular`

use nalgebra::DVector;
use sheaf_filters::irregular::ContinuousSystem;
use sheaf_filters::plot::{Mark, Panel, Series, save_svg};
use sheaf_filters::prng::SplitMix64;
use sheaf_filters::{Complex, TopologicalFilter};

fn signal(t: f64) -> f64 {
    (2.0 * std::f64::consts::PI * 0.6 * t).sin() + if (t / 2.0).fract() < 0.5 { 0.6 } else { -0.6 }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sys = ContinuousSystem::butterworth2(2.0 * std::f64::consts::PI * 1.0); // 1 Hz cutoff
    let mut rng = SplitMix64::new(11);
    // bursts of fast samples separated by long silences, as from an event-based sensor
    let mut times = vec![0.0];
    while *times.last().unwrap() < 6.0 {
        let dt = if rng.uniform() < 0.7 {
            rng.range(0.01, 0.05)
        } else {
            rng.range(0.15, 0.45)
        };
        times.push(times.last().unwrap() + dt);
    }
    let u: Vec<f64> = times.iter().map(|&t| signal(t)).collect();

    // the sheaf: one exact ZOH discretisation per edge
    let tf = sys.sheaf_on_times(&times)?;
    let (c, y) = tf.run_on_line(&u, &DVector::zeros(2))?;

    // independent reference: RK4 on the ODE with the same held input
    let truth = sys.rk4_held(&times, &u, 500);

    // the common shortcut: pretend the samples are uniform at the mean rate
    let mean_dt = (times.last().unwrap() - times[0]) / (times.len() - 1) as f64;
    let (a, b) = sys.zoh(mean_dt);
    let ss = sheaf_filters::StateSpace::new(a, b, sys.c.clone(), sys.d)?;
    let naive = TopologicalFilter::from_state_space(Complex::line(times.len()), &ss)?
        .run_on_line(&u, &DVector::zeros(2))?
        .1;

    let err = |v: &[f64]| {
        v.iter()
            .zip(&truth)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0, f64::max)
    };
    let gaps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    println!(
        "{} samples, gaps from {:.3} s to {:.3} s",
        times.len(),
        gaps.iter().cloned().fold(f64::MAX, f64::min),
        gaps.iter().cloned().fold(0.0, f64::max)
    );
    println!(
        "consistency radius of the computed section: {:.1e}",
        tf.sheaf().consistency_radius(&c)
    );
    println!("max |sheaf (per-edge maps) - RK4| = {:.1e}", err(&y));
    println!("max |uniform-rate shortcut - RK4| = {:.1e}", err(&naive));

    // a dense curve of the true continuous output, for the figure
    let mut fine_t = Vec::new();
    let mut fine_u = Vec::new();
    for k in 0..times.len() - 1 {
        let steps = 20;
        for j in 0..steps {
            fine_t.push(times[k] + (times[k + 1] - times[k]) * j as f64 / steps as f64);
            fine_u.push(u[k]);
        }
    }
    fine_t.push(*times.last().unwrap());
    fine_u.push(*u.last().unwrap());
    let fine_y = sys.rk4_held(&fine_t, &fine_u, 50);

    let zip = |t: &[f64], v: &[f64]| t.iter().copied().zip(v.iter().copied()).collect::<Vec<_>>();
    save_svg(
        "figures/irregular.svg",
        (900, 420),
        &[Panel {
            title: "1 Hz Butterworth low-pass on irregularly sampled data".into(),
            x_label: "time (s)".into(),
            y_label: "output".into(),
            series: vec![
                Series::new(
                    "exact continuous response",
                    zip(&fine_t, &fine_y),
                    Mark::Line,
                ),
                Series::new("sheaf with per-edge maps", zip(&times, &y), Mark::Dots),
                Series::new("uniform-rate shortcut", zip(&times, &naive), Mark::Dots),
            ],
        }],
    )?;
    println!("wrote figures/irregular.svg");
    Ok(())
}
