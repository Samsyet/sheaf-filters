//! Throughput of section extension against a plain difference equation.
//!
//! `cargo run --release --example throughput`

use sheaf_filters::applications::stream_in_blocks;
use sheaf_filters::lti::Lti;
use sheaf_filters::prng::SplitMix64;
use sheaf_filters::realization::StateSpace;
use std::time::Instant;

fn rate(n: usize, f: impl Fn() -> Vec<f64>) -> f64 {
    let _ = f(); // warm up
    let t = Instant::now();
    let reps = 3;
    for _ in 0..reps {
        std::hint::black_box(f());
    }
    (n * reps) as f64 / t.elapsed().as_secs_f64() / 1e6
}

fn main() {
    let n = 1_000_000;
    let mut rng = SplitMix64::new(1);
    let u: Vec<f64> = (0..n).map(|_| rng.gaussian()).collect();
    println!("{n} samples, million samples per second (single core)\n");
    println!(
        "{:<28}{:>16}{:>16}{:>12}",
        "filter", "difference eq.", "sheaf, blocks", "max diff"
    );
    for order in [2, 4, 8] {
        let sections = Lti::butterworth(order, 0.1, false).unwrap();
        let ss = StateSpace::cascade(&sections).unwrap();
        let direct = || {
            let mut y = u.clone();
            for s in &sections {
                y = s.filter(&y);
            }
            y
        };
        let sheaf = || stream_in_blocks(&ss, &u, 4096).unwrap();
        let diff = direct()
            .iter()
            .zip(sheaf())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!(
            "{:<28}{:>16.1}{:>16.1}{:>12.1e}",
            format!("Butterworth, order {order}"),
            rate(n, direct),
            rate(n, sheaf),
            diff
        );
    }
}
