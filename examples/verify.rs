//! Runs every sheaf construction on many random stable filters and reports
//! the worst disagreement with the classical difference equation.
//!
//! `cargo run --release --example verify`

use nalgebra::{Complex as C64, DMatrix, DVector};
use sheaf_filters::prng::SplitMix64;
use sheaf_filters::{Complex, Lti, PaperOutputMap, StateSpace, TopologicalFilter};

fn random_filter(rng: &mut SplitMix64) -> Lti {
    let n = 1 + (rng.next_u64() % 8) as usize;
    let mut roots = Vec::new();
    while roots.len() < n {
        let r = rng.range(0.0, 0.97);
        let th = rng.range(0.0, std::f64::consts::PI);
        if n - roots.len() >= 2 {
            roots.push(C64::from_polar(r, th));
            roots.push(C64::from_polar(r, -th));
        } else {
            roots.push(C64::new(r * th.cos(), 0.0));
        }
    }
    let b: Vec<f64> = (0..=n).map(|_| rng.gaussian()).collect();
    Lti::new(&b, &Lti::poly_from_roots(&roots)).expect("valid")
}

fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let scale = 1.0 + b.iter().map(|v| v.abs()).fold(0.0, f64::max);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / scale
}

fn main() {
    let trials = 2000;
    let mut rng = SplitMix64::new(2026);
    let names = [
        "Essl sheaf (corrected o), streamed",
        "DF-II state-space sheaf",
        "transposed DF-II sheaf",
        "random change of state basis",
        "global solve [δ; i; pin] c = [0; u; 0]",
    ];
    let mut worst = [0.0f64; 5];
    let mut printed_worst = 0.0f64;
    for k in 0..trials {
        let f = random_filter(&mut rng);
        let n = f.order();
        let len = 2 + (rng.next_u64() % 200) as usize;
        let u: Vec<f64> = (0..len).map(|_| rng.range(-1.0, 1.0)).collect();
        let reference = f.filter(&u);
        let zero = DVector::zeros(n);

        let essl = TopologicalFilter::essl_iir(&f, len, PaperOutputMap::Corrected).unwrap();
        worst[0] = worst[0].max(rel_err(&essl.run_on_line(&u, &zero).unwrap().1, &reference));

        let dfii = StateSpace::direct_form_ii(&f);
        let t = DMatrix::identity(n, n) + DMatrix::from_fn(n, n, |_, _| 0.3 * rng.gaussian());
        let systems = [
            dfii.clone(),
            StateSpace::transposed_direct_form_ii(&f),
            dfii.similarity(&t).unwrap(),
        ];
        for (slot, ss) in systems.iter().enumerate() {
            let tf = TopologicalFilter::from_state_space(Complex::line(len), ss).unwrap();
            worst[slot + 1] =
                worst[slot + 1].max(rel_err(&tf.run_on_line(&u, &zero).unwrap().1, &reference));
        }
        if k % 10 == 0 && len <= 60 {
            let pin = (0, essl.sheaf().head_map(0).clone(), zero.clone());
            let g = essl.solve_global(&u, &[pin]).unwrap();
            assert_eq!(g.nullity, 0);
            worst[4] = worst[4].max(rel_err(&g.outputs, &reference));
        }
        let printed = TopologicalFilter::essl_iir(&f, len, PaperOutputMap::AsPrintedEq19).unwrap();
        printed_worst = printed_worst.max(rel_err(
            &printed.run_on_line(&u, &zero).unwrap().1,
            &reference,
        ));
    }
    println!("{trials} random stable filters, orders 1-8, inputs of 2-201 samples");
    println!("worst error relative to (1 + max|y|):\n");
    for (name, w) in names.iter().zip(worst) {
        println!("  {name:<42} {w:.1e}");
    }
    println!(
        "  {:<42} {printed_worst:.1e}   <- the paper's eq. (19)",
        "Essl sheaf, o as printed"
    );
}
