//! Property tests: every sheaf construction computes exactly the classical
//! filter, for random stable filters, random inputs and random state bases.

use nalgebra::{Complex as C64, DMatrix, DVector};
use proptest::prelude::*;
use sheaf_filters::{Complex, Lti, PaperOutputMap, StateSpace, TopologicalFilter};

/// A random stable filter of order `n`: poles inside radius 0.95 (in
/// conjugate pairs), arbitrary numerator.
fn stable_filter() -> impl Strategy<Value = Lti> {
    (1usize..=6).prop_flat_map(|n| {
        (
            prop::collection::vec((0.0f64..0.95, 0.0f64..std::f64::consts::PI), n),
            prop::collection::vec(-2.0f64..2.0, n + 1),
        )
            .prop_map(move |(polar, b)| {
                let mut roots = Vec::new();
                let mut k = 0;
                while roots.len() < n {
                    let (r, th) = polar[k];
                    if n - roots.len() >= 2 {
                        roots.push(C64::from_polar(r, th));
                        roots.push(C64::from_polar(r, -th));
                    } else {
                        roots.push(C64::new(r * th.cos(), 0.0));
                    }
                    k += 1;
                }
                Lti::new(&b, &Lti::poly_from_roots(&roots)).unwrap()
            })
    })
}

fn signal(len: std::ops::Range<usize>) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1.0f64..1.0, len)
}

fn max_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn tol(y: &[f64]) -> f64 {
    1e-9 * (1.0 + y.iter().map(|v| v.abs()).fold(0.0, f64::max))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn essl_corrected_sheaf_equals_difference_equation(f in stable_filter(), u in signal(2..120)) {
        let reference = f.filter(&u);
        let tf = TopologicalFilter::essl_iir(&f, u.len(), PaperOutputMap::Corrected).unwrap();
        let (c, y) = tf.run_on_line(&u, &DVector::zeros(f.order())).unwrap();
        prop_assert!(max_err(&y, &reference) < tol(&reference));
        prop_assert!(tf.sheaf().consistency_radius(&c) < 1e-9 * (1.0 + c.amax()));
    }

    #[test]
    fn every_realization_gives_the_same_filter(
        f in stable_filter(),
        u in signal(2..80),
        perturb in prop::collection::vec(-0.3f64..0.3, 36),
    ) {
        let n = f.order();
        let reference = f.filter(&u);
        let t = DMatrix::identity(n, n) + DMatrix::from_fn(n, n, |i, j| perturb[i * 6 + j]);
        prop_assume!(t.clone().try_inverse().is_some());
        let dfii = StateSpace::direct_form_ii(&f);
        for ss in [dfii.clone(), StateSpace::transposed_direct_form_ii(&f), dfii.similarity(&t).unwrap()] {
            let tf = TopologicalFilter::from_state_space(Complex::line(u.len()), &ss).unwrap();
            let (_, y) = tf.run_on_line(&u, &DVector::zeros(n)).unwrap();
            prop_assert!(max_err(&y, &reference) < 1e-7 * (1.0 + reference.iter().map(|v| v.abs()).fold(0.0, f64::max)));
        }
    }

    #[test]
    fn global_solve_equals_streaming(f in stable_filter(), u in signal(2..20)) {
        let n = f.order();
        let tf = TopologicalFilter::essl_iir(&f, u.len(), PaperOutputMap::Corrected).unwrap();
        let (_, y) = tf.run_on_line(&u, &DVector::zeros(n)).unwrap();
        let pin = (0, tf.sheaf().head_map(0).clone(), DVector::zeros(n));
        let g = tf.solve_global(&u, &[pin]).unwrap();
        prop_assert_eq!(g.nullity, 0);
        prop_assert!(max_err(&g.outputs, &y) < 1e-7 * (1.0 + y.iter().map(|v| v.abs()).fold(0.0, f64::max)));
        // and without the pin there are exactly N free directions: the initial state
        prop_assert_eq!(tf.solve_global(&u, &[]).unwrap().nullity, n);
        // dim H⁰ = T + N: one free input per sample plus the initial state
        prop_assert_eq!(tf.sheaf().cohomology(), (u.len() + n, 0));
    }

    #[test]
    fn printed_eq19_is_off_by_exactly_b0_times_the_feedback(f in stable_filter(), u in signal(2..60)) {
        let n = f.order();
        let printed = TopologicalFilter::essl_iir(&f, u.len(), PaperOutputMap::AsPrintedEq19).unwrap();
        let (_, yp) = printed.run_on_line(&u, &DVector::zeros(n)).unwrap();
        let y = f.filter(&u);
        // w = (1/A) u is the internal all-pole signal; the printed map adds b0·(u − w)
        let mut a_only = vec![0.0; n + 1];
        a_only[0] = 1.0;
        let w = Lti::new(&a_only, f.a()).unwrap().filter(&u);
        let b0 = f.b()[0];
        let predicted: Vec<f64> = (0..u.len()).map(|t| y[t] + b0 * (u[t] - w[t])).collect();
        prop_assert!(max_err(&yp, &predicted) < tol(&y));
    }
}
