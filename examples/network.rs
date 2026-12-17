//! Tracking a target with a network of sensors, as a sheaf on sensors × time.
//!
//! Five sensors on a ring watch a target moving in the plane (constant-
//! velocity model, state (px, vx, py, vy)). Each measures one linear
//! combination, so **no sensor can track the target alone**; each keeps its
//! own copy of the state, and links ask neighbouring copies to agree. The
//! weighted least-squares section of this sheaf is the network's estimate.
//!
//! Shown: observability from sections, agreement with the classical
//! Kalman/RTS smoother, the cohomology count, and a sensor that develops a
//! fault being found by inconsistency and removed.
//!
//! `cargo run --release --example network`

use nalgebra::{DMatrix, DVector};
use sheaf_filters::network::{
    Readings, Sensor, SensorNetwork, unobservable_dimension, unobservable_dimension_classical,
};
use sheaf_filters::plot::{Mark, Panel, Series, save_svg};
use sheaf_filters::prng::SplitMix64;

const T: usize = 300;
const DT: f64 = 0.1;
const FAULT_SENSOR: usize = 2;
const FAULT_START: usize = 180;
const FAULT_BIAS: f64 = 3.0;

fn network() -> SensorNetwork {
    let a = DMatrix::from_row_slice(
        4,
        4,
        &[
            1.0, DT, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, DT, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    let q1 = DMatrix::from_row_slice(2, 2, &[DT.powi(3) / 3.0, DT * DT / 2.0, DT * DT / 2.0, DT]);
    let mut q = DMatrix::zeros(4, 4);
    q.view_mut((0, 0), (2, 2)).copy_from(&q1);
    q.view_mut((2, 2), (2, 2)).copy_from(&q1);
    let row = |v: [f64; 4]| DMatrix::from_row_slice(1, 4, &v);
    let r2 = std::f64::consts::FRAC_1_SQRT_2;
    let sensor = |name: &str, c, sigma| Sensor {
        name: name.into(),
        c,
        sigma,
    };
    SensorNetwork {
        a,
        q: q * 0.5,
        prior_mean: DVector::zeros(4),
        prior_cov: DMatrix::identity(4, 4) * 100.0,
        sensors: vec![
            sensor("east position", row([1.0, 0.0, 0.0, 0.0]), 0.5),
            sensor("north position", row([0.0, 0.0, 1.0, 0.0]), 0.5),
            sensor("diagonal position", row([r2, 0.0, r2, 0.0]), 0.5),
            sensor("east speed (Doppler)", row([0.0, 1.0, 0.0, 0.0]), 0.2),
            sensor("anti-diagonal position", row([r2, 0.0, -r2, 0.0]), 0.5),
        ],
        links: vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)],
    }
}

/// A smooth random trajectory and noisy readings; sensor 2 develops a bias.
fn simulate(net: &SensorNetwork, seed: u64) -> (Vec<DVector<f64>>, Readings) {
    let mut rng = SplitMix64::new(seed);
    let mut x = DVector::from_vec(vec![0.0, 2.0, 0.0, 1.0]);
    let (mut truth, mut y) = (
        Vec::with_capacity(T),
        vec![Vec::with_capacity(T); net.sensors.len()],
    );
    let chol = net
        .q
        .clone()
        .cholesky()
        .expect("Q is positive definite")
        .l();
    for n in 0..T {
        truth.push(x.clone());
        for (s, sen) in net.sensors.iter().enumerate() {
            let mut v = &sen.c * &x + DVector::from_fn(1, |_, _| sen.sigma * rng.gaussian());
            if s == FAULT_SENSOR && n >= FAULT_START {
                v[0] += FAULT_BIAS;
            }
            y[s].push(Some(v));
        }
        x = &net.a * x + &chol * DVector::from_fn(4, |_, _| rng.gaussian());
    }
    (truth, y)
}

fn rms_position(est: &[DVector<f64>], truth: &[DVector<f64>]) -> f64 {
    let s: f64 = est
        .iter()
        .zip(truth)
        .map(|(e, t)| (e[0] - t[0]).powi(2) + (e[2] - t[2]).powi(2))
        .sum();
    (s / est.len() as f64).sqrt()
}

fn main() {
    let net = network();
    let names: Vec<&str> = net.sensors.iter().map(|s| s.name.as_str()).collect();

    println!("Observability: unobservable directions of the state (0 = can track)");
    println!("{:<34}{:>10}{:>11}", "sensors", "sections", "classical");
    let cs: Vec<&DMatrix<f64>> = net.sensors.iter().map(|s| &s.c).collect();
    let mut subsets: Vec<Vec<usize>> = (0..net.sensors.len()).map(|k| vec![k]).collect();
    subsets.push(vec![0, 1]);
    subsets.push((0..net.sensors.len()).collect());
    for sub in &subsets {
        let c: Vec<&DMatrix<f64>> = sub.iter().map(|&k| cs[k]).collect();
        let label = if sub.len() == net.sensors.len() {
            "whole network".to_string()
        } else {
            sub.iter()
                .map(|&k| names[k])
                .collect::<Vec<_>>()
                .join(" + ")
        };
        println!(
            "{label:<34}{:>10}{:>11}",
            unobservable_dimension(&net.a, &c, 8).expect("rank"),
            unobservable_dimension_classical(&net.a, &c)
        );
    }

    let sheaf = net.sheaf(6).expect("sheaf");
    let (h0, h1) = sheaf.cohomology();
    let (v, e) = (sheaf.complex().n_vertices(), sheaf.complex().n_edges());
    println!(
        "\nCohomology of the network sheaf over 6 time steps: dim H⁰ = {h0}, dim H¹ = {h1} \
         (= N·β₁ = 4·{})",
        e + 1 - v
    );

    // clean run: compare with the classical smoother
    let (truth, y) = simulate(&net, 7);
    let clean: Readings = y
        .iter()
        .enumerate()
        .map(|(s, r)| {
            r.iter()
                .enumerate()
                .map(|(n, v)| {
                    v.as_ref().map(|v| {
                        let mut v = v.clone();
                        if s == FAULT_SENSOR && n >= FAULT_START {
                            v[0] -= FAULT_BIAS;
                        }
                        v
                    })
                })
                .collect()
        })
        .collect();
    let rts = net.rts(&clean).expect("rts");
    let central = net.estimate_centralised(&clean).expect("central");
    let gap = |a: &[DVector<f64>]| {
        a.iter()
            .zip(&rts)
            .map(|(x, r)| (x - r).amax())
            .fold(0.0, f64::max)
    };
    println!("\nAgainst the Kalman/Rauch–Tung–Striebel smoother ({T} steps, no fault):");
    println!(
        "  centralised sheaf section (one copy, one line)   max difference {:.1e}",
        gap(&central)
    );
    println!("  distributed: each sensor's own copy, links of weight λ");
    for lambda in [1.0, 10.0, 100.0, 1000.0] {
        let est = net.estimate(&clean, lambda).expect("estimate");
        let worst = est.states.iter().map(|s| gap(s)).fold(0.0, f64::max);
        println!(
            "    λ = {lambda:>6}: max difference {worst:.1e}, {} conjugate-gradient iterations",
            est.iterations
        );
    }
    println!(
        "  position error vs truth: smoother {:.3} m, sheaf {:.3} m",
        rms_position(&rts, &truth),
        rms_position(&central, &truth)
    );

    // faulty run: sensor 2 reads 3 m too high from step 180
    println!(
        "\nFault: sensor '{}' reads {FAULT_BIAS} m too high from step {FAULT_START}",
        names[FAULT_SENSOR]
    );
    let lambda = 10.0;
    let naive = net.estimate(&y, lambda).expect("estimate");
    // leave-one-out: predict each sensor from all the others (the network
    // stays observable without any single sensor, so this is possible)
    for k in 0..net.sensors.len() {
        let rest: Vec<&DMatrix<f64>> = (0..net.sensors.len())
            .filter(|&j| j != k)
            .map(|j| cs[j])
            .collect();
        assert_eq!(unobservable_dimension_classical(&net.a, &rest), 0);
    }
    // sequential isolation: score, declare the most-flagged sensor faulty
    // (flagged at 3 of 5 consecutive steps) from its first flag on, remove
    // those readings, and score again until nothing more is declared
    let mut skip = vec![vec![false; T]; net.sensors.len()];
    let mut first_scores: Option<Vec<Vec<f64>>> = None;
    let mut last_scores: Vec<Vec<f64>>;
    loop {
        let masked: Readings = y
            .iter()
            .zip(&skip)
            .map(|(r, sk)| {
                r.iter()
                    .zip(sk)
                    .map(|(v, &k)| if k { None } else { v.clone() })
                    .collect()
            })
            .collect();
        let score = net.fault_scores(&masked).expect("scores");
        // a reading is flagged when it disagrees with the rest of the
        // network by more than 4.5 standard deviations, most of any sensor
        let flagged: Vec<Vec<bool>> = (0..net.sensors.len())
            .map(|s| {
                (0..T)
                    .map(|n| {
                        let best = (0..net.sensors.len())
                            .map(|k| score[k][n])
                            .fold(0.0, f64::max);
                        score[s][n] > 4.5 && score[s][n] >= best
                    })
                    .collect()
            })
            .collect();
        if first_scores.is_none() {
            first_scores = Some(score.clone());
        }
        last_scores = score;
        let onset = |f: &[bool]| {
            (0..T.saturating_sub(4))
                .find(|&n| f[n..n + 5].iter().filter(|&&b| b).count() >= 3)
                .map(|st| (st..st + 5).find(|&n| f[n]).unwrap_or(st))
        };
        let worst = (0..net.sensors.len())
            .filter_map(|s| {
                onset(&flagged[s]).map(|o| (s, o, flagged[s].iter().filter(|&&b| b).count()))
            })
            .max_by_key(|&(_, _, count)| count);
        let Some((s, first, count)) = worst else {
            break;
        };
        println!(
            "  declared faulty: '{}' from step {first} ({count} readings flagged)",
            names[s]
        );
        skip[s][first..].iter_mut().for_each(|b| *b = true);
    }
    let score = first_scores.expect("scored at least once");
    let robust = net.estimate_without(&y, lambda, &skip).expect("estimate");
    let mean_copy = |e: &sheaf_filters::network::NetworkEstimate| -> Vec<DVector<f64>> {
        (0..T)
            .map(|n| e.states.iter().map(|s| &s[n]).sum::<DVector<f64>>() / e.states.len() as f64)
            .collect()
    };
    let (m_naive, m_robust) = (mean_copy(&naive), mean_copy(&robust));
    let tail = |e: &[DVector<f64>]| rms_position(&e[FAULT_START..], &truth[FAULT_START..]);
    println!(
        "  position error after the fault: trusting every sensor {:.3} m, \
         after removing the flagged one {:.3} m",
        tail(&m_naive),
        tail(&m_robust)
    );

    let t = |n: usize| n as f64 * DT;
    let path = |e: &[DVector<f64>]| e.iter().map(|x| (x[0], x[2])).collect::<Vec<_>>();
    save_svg(
        concat!(env!("CARGO_MANIFEST_DIR"), "/figures/network.svg"),
        (1000, 760),
        &[
            Panel {
                title: "Target track (north vs east, m): truth and the network's sheaf estimate"
                    .into(),
                x_label: "east (m)".into(),
                y_label: "north (m)".into(),
                series: vec![
                    Series::new("truth", path(&truth), Mark::Line),
                    Series::new(
                        "sheaf section, faulty sensor removed",
                        path(&m_robust),
                        Mark::Line,
                    ),
                    Series::new("trusting every sensor", path(&m_naive), Mark::Line),
                ],
            },
            Panel {
                title: format!(
                    "Leave-one-out fault score: sensor '{}' fails at {:.0} s (flag above 4.5)",
                    names[FAULT_SENSOR],
                    t(FAULT_START)
                ),
                x_label: "time (s)".into(),
                y_label: "fault score".into(),
                series: vec![
                    Series::new(
                        &format!("'{}'", names[FAULT_SENSOR]),
                        (0..T).map(|n| (t(n), score[FAULT_SENSOR][n])).collect(),
                        Mark::Line,
                    ),
                    Series::new(
                        "the other four, once it is removed (largest)",
                        (0..T)
                            .map(|n| {
                                (
                                    t(n),
                                    (0..net.sensors.len())
                                        .filter(|&s| s != FAULT_SENSOR)
                                        .map(|s| last_scores[s][n])
                                        .fold(0.0, f64::max),
                                )
                            })
                            .collect(),
                        Mark::Line,
                    ),
                ],
            },
        ],
    )
    .expect("write figure");
    println!("\nwrote figures/network.svg");
}
