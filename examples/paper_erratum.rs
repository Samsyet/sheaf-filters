//! Essl's IIR sheaf with the output map as printed (eq. 19) versus corrected,
//! against the classical difference equation.
//!
//! `cargo run --release --example paper_erratum`

use nalgebra::DVector;
use sheaf_filters::plot::{Mark, Panel, Series, save_svg};
use sheaf_filters::{Lti, PaperOutputMap, TopologicalFilter};

fn run(f: &Lti, u: &[f64], map: PaperOutputMap) -> Vec<f64> {
    let tf = TopologicalFilter::essl_iir(f, u.len(), map).expect("valid filter");
    tf.run_on_line(u, &DVector::zeros(f.order()))
        .expect("line complex")
        .1
}

fn max_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // a resonant band-pass: poles at radius 0.9, zeros at z = ±1
    let f = Lti::new(&[1.0, 0.0, -1.0], &[1.0, -1.6, 0.81])?;
    let len = 40;
    let mut u = vec![0.0; len];
    u[0] = 1.0;
    let reference = f.filter(&u);
    let corrected = run(&f, &u, PaperOutputMap::Corrected);
    let printed = run(&f, &u, PaperOutputMap::AsPrintedEq19);

    println!("Impulse response of H(z) = (1 - z^-2) / (1 - 1.6 z^-1 + 0.81 z^-2)");
    println!(
        "  max |corrected sheaf - difference equation| = {:.2e}",
        max_err(&corrected, &reference)
    );
    println!(
        "  max |printed eq.19   - difference equation| = {:.2e}",
        max_err(&printed, &reference)
    );
    println!();
    println!("{:<40} {:>12} {:>12}", "filter", "corrected", "as printed");
    let cases: Vec<(&str, Lti, PaperOutputMap)> = vec![
        (
            "FIR 0.5 + 0.3z^-1 + 0.2z^-2",
            Lti::new(&[0.5, 0.3, 0.2], &[1.0])?,
            PaperOutputMap::AsPrintedEq19,
        ),
        (
            "Butterworth LP, fc = 0.1",
            Lti::butterworth2_lowpass(0.1)?,
            PaperOutputMap::AsPrintedEq19,
        ),
        ("resonator above", f.clone(), PaperOutputMap::AsPrintedEq19),
        (
            "all-pole 1/(1-0.7z^-1-0.1z^-2), eq.14",
            Lti::new(&[1.0], &[1.0, -0.7, -0.1])?,
            PaperOutputMap::AsPrintedEq14,
        ),
    ];
    let mut rng = sheaf_filters::prng::SplitMix64::new(1);
    let noise: Vec<f64> = (0..200).map(|_| rng.gaussian()).collect();
    for (name, g, printed_map) in cases {
        let r = g.filter(&noise);
        println!(
            "{:<40} {:>12.2e} {:>12.2e}",
            name,
            max_err(&run(&g, &noise, PaperOutputMap::Corrected), &r),
            max_err(&run(&g, &noise, printed_map), &r)
        );
    }

    let pts = |v: &[f64]| {
        v.iter()
            .enumerate()
            .map(|(t, &y)| (t as f64, y))
            .collect::<Vec<_>>()
    };
    save_svg(
        "figures/paper_erratum.svg",
        (900, 420),
        &[Panel {
            title: "Impulse response: output map as printed (eq. 19) vs corrected".into(),
            x_label: "sample n".into(),
            y_label: "h[n]".into(),
            series: vec![
                Series::new("difference equation", pts(&reference), Mark::Line),
                Series::new("sheaf, corrected o", pts(&corrected), Mark::Dots),
                Series::new("sheaf, eq. (19) as printed", pts(&printed), Mark::Dots),
            ],
        }],
    )?;
    println!("\nwrote figures/paper_erratum.svg");
    Ok(())
}
