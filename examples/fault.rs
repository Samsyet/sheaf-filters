//! Locating corrupted samples in a measured input/output record by fitting
//! a global section of the filter sheaf in the ℓ¹ sense.
//!
//! `cargo run --release --example fault`

use nalgebra::DVector;
use sheaf_filters::fault::locate_faults;
use sheaf_filters::plot::{Mark, Panel, Series, save_svg};
use sheaf_filters::prng::SplitMix64;
use sheaf_filters::{Complex, Lti, StateSpace, TopologicalFilter};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f = Lti::butterworth2_lowpass(0.06)?;
    let ss = StateSpace::direct_form_ii(&f);
    let len = 150;
    let mut rng = SplitMix64::new(5);
    let u: Vec<f64> = (0..len)
        .map(|t| (0.21 * t as f64).sin() + 0.6 * (0.037 * t as f64).cos() + 0.3 * rng.gaussian())
        .collect();
    let x0 = DVector::from_vec(vec![0.7, -0.4]); // unknown initial state
    let y_clean = ss.simulate(&u, &x0);

    // measurement: small sensor noise everywhere, plus three faults
    let mut u_meas: Vec<f64> = u.iter().map(|v| v + 1e-3 * rng.gaussian()).collect();
    let mut y_meas: Vec<f64> = y_clean.iter().map(|v| v + 1e-3 * rng.gaussian()).collect();
    let faults = [(37usize, true, 0.5), (88, false, -1.2), (121, true, -0.35)];
    for &(t, is_out, size) in &faults {
        if is_out {
            y_meas[t] += size
        } else {
            u_meas[t] += size
        }
    }

    let tf = TopologicalFilter::from_state_space(Complex::line(len), &ss)?;
    let report = locate_faults(&tf, &u_meas, &y_meas, 60, 0.05)?;
    println!("injected faults (sample, channel, size):");
    for &(t, o, s) in &faults {
        println!(
            "  {t:>4}  {:<6} {s:+.3}",
            if o { "output" } else { "input" }
        );
    }
    println!("flagged by the sheaf fit (|residual| > 0.05):");
    for (t, o, r) in report.flagged(0.05) {
        println!(
            "  {t:>4}  {:<6} {r:+.3}",
            if o { "output" } else { "input" }
        );
    }

    let pts = |v: &[f64]| {
        v.iter()
            .enumerate()
            .map(|(t, &y)| (t as f64, y))
            .collect::<Vec<_>>()
    };
    save_svg(
        "figures/fault.svg",
        (900, 640),
        &[
            Panel {
                title: "Measured output (3 corrupted samples) and the fitted global section".into(),
                x_label: "sample n".into(),
                y_label: "y[n]".into(),
                series: vec![
                    Series::new("fitted section", pts(&report.fitted_outputs), Mark::Line),
                    Series::new("measured", pts(&y_meas), Mark::Dots),
                ],
            },
            Panel {
                title: "Residual = measured − section: the faults stand out".into(),
                x_label: "sample n".into(),
                y_label: "residual".into(),
                series: vec![
                    Series::new("output channel", pts(&report.output_residuals), Mark::Line),
                    Series::new("input channel", pts(&report.input_residuals), Mark::Line),
                ],
            },
        ],
    )?;
    println!("wrote figures/fault.svg");
    Ok(())
}
