//! Filters on networks: state estimation over a sensor network as a sheaf.
//!
//! The complex is *sensors × time*. Vertex `(s, n)` holds sensor `s`'s copy
//! of the state `x_n ∈ ℝᴺ`. A **time edge** `(s, n) → (s, n+1)` restricts by
//! `A` on its tail and `I` on its head, so agreement is the dynamics
//! `x_{n+1} = A x_n`. A **link edge** `(s, n) → (s', n)` between neighbouring
//! sensors restricts by `I` on both ends, so agreement is consensus. Every
//! restriction map is invertible (when `A` is), so the sheaf is a local
//! system; going round any square `(s,n) → (s,n+1) → (s',n+1) → (s',n) → (s,n)`
//! multiplies by `A·I·A⁻¹·I = I`, so its monodromy is trivial and
//! `H^k ≅ ℝᴺ ⊗ H^k(graph)`: `dim H⁰ = N`, `dim H¹ = N·β₁`.
//!
//! With noisy measurements `y = C_s x + v` there is no exact section, and the
//! estimate is the **weighted least-squares section**: minimise
//!
//! ```text
//!   Σ_time edges ‖x_{n+1} − A x_n‖²_{Q⁻¹/S} + λ Σ_links ‖x_{s'} − x_s‖²
//!     + Σ_s Σ_n ‖C_s x_{s,n} − y_{s,n}‖²_{1/σ_s²} + Σ_s ‖x_{s,0} − m₀‖²_{P₀⁻¹/S}
//! ```
//!
//! whose normal equations are a weighted sheaf Laplacian plus measurement
//! terms. With all copies forced equal (`λ → ∞`) this is exactly the
//! objective of the Rauch–Tung–Striebel smoother; [`SensorNetwork::rts`] is
//! that classical smoother, used as the reference.

use crate::complex::Complex;
use crate::linalg::Svd;
use crate::sheaf::CellularSheaf;
use crate::sparse::{Csr, chain_pcg, chain_selected_inverse};
use crate::{Error, Result};
use nalgebra::{DMatrix, DVector};

/// A linear sensor: it measures `C x` with noise of standard deviation `sigma`.
#[derive(Debug, Clone)]
pub struct Sensor {
    /// Name, for reports.
    pub name: String,
    /// Measurement map `C` (`p × N`).
    pub c: DMatrix<f64>,
    /// Measurement noise standard deviation.
    pub sigma: f64,
}

/// A linear system watched by a network of sensors.
#[derive(Debug, Clone)]
pub struct SensorNetwork {
    /// State transition `A`.
    pub a: DMatrix<f64>,
    /// Process noise covariance `Q`.
    pub q: DMatrix<f64>,
    /// Prior mean of the initial state.
    pub prior_mean: DVector<f64>,
    /// Prior covariance of the initial state.
    pub prior_cov: DMatrix<f64>,
    /// The sensors.
    pub sensors: Vec<Sensor>,
    /// Communication links between sensors.
    pub links: Vec<(usize, usize)>,
}

/// Measurements: `y[s][n]` is sensor `s`'s reading at time `n`, if any.
pub type Readings = Vec<Vec<Option<DVector<f64>>>>;

/// A network estimate.
#[derive(Debug, Clone)]
pub struct NetworkEstimate {
    /// `states[s][n]`: sensor `s`'s copy of the state at time `n`.
    pub states: Vec<Vec<DVector<f64>>>,
    /// Conjugate-gradient iterations used.
    pub iterations: usize,
    /// `residuals[s][n]`: normalised measurement residual
    /// `‖C_s x_{s,n} − y_{s,n}‖ / σ_s` (zero where there is no reading).
    pub residuals: Vec<Vec<f64>>,
    /// `disagreement[s][n]`: the largest link discrepancy `‖x_{s,n} − x_{s',n}‖`
    /// over the neighbours `s'` of `s`.
    pub disagreement: Vec<Vec<f64>>,
    /// For a centralised estimate: the posterior covariance of the state at
    /// each time (diagonal blocks of the inverse normal matrix). Empty for a
    /// distributed estimate.
    pub covariances: Vec<DMatrix<f64>>,
}

/// One weighted constraint on a single vertex stalk: `‖M c_v − value‖²_W`.
struct Pin {
    vertex: usize,
    map: DMatrix<f64>,
    value: DVector<f64>,
    weight: DMatrix<f64>,
}

impl SensorNetwork {
    fn n(&self) -> usize {
        self.a.nrows()
    }

    fn check(&self, y: &Readings, t: usize) -> Result<()> {
        let n = self.n();
        if self.a.shape() != (n, n) || self.q.shape() != (n, n) || self.prior_mean.len() != n {
            return Err(Error::Invalid(
                "A, Q and the prior must be N-dimensional".into(),
            ));
        }
        if self
            .sensors
            .iter()
            .any(|s| s.c.ncols() != n || s.sigma <= 0.0)
        {
            return Err(Error::Invalid(
                "every sensor needs an N-column map and σ > 0".into(),
            ));
        }
        if y.len() != self.sensors.len() || y.iter().any(|r| r.len() != t) {
            return Err(Error::Invalid(
                "one reading slot per sensor per time".into(),
            ));
        }
        if self
            .links
            .iter()
            .any(|&(a, b)| a >= self.sensors.len() || b >= self.sensors.len() || a == b)
        {
            return Err(Error::Invalid(
                "links must join two different sensors".into(),
            ));
        }
        Ok(())
    }

    /// The sensors × time complex for `groups` copies: vertex `n·G + g`.
    fn complex(groups: usize, links: &[(usize, usize)], t: usize) -> Result<Complex> {
        let mut edges = Vec::new();
        for n in 0..t {
            for g in 0..groups {
                if n + 1 < t {
                    edges.push((n * groups + g, (n + 1) * groups + g));
                }
            }
            for &(a, b) in links {
                edges.push((n * groups + a, n * groups + b));
            }
        }
        Complex::new(groups * t, edges)
    }

    /// The (unweighted) state sheaf on the sensors × time complex, one copy
    /// of the state per sensor.
    pub fn sheaf(&self, t: usize) -> Result<CellularSheaf> {
        let (n, s) = (self.n(), self.sensors.len());
        let cx = Self::complex(s, &self.links, t)?;
        let id = DMatrix::<f64>::identity(n, n);
        let maps = cx
            .edges()
            .iter()
            .map(|&(a, b)| {
                if b == a + s {
                    (self.a.clone(), id.clone())
                } else {
                    (id.clone(), id.clone())
                }
            })
            .collect();
        CellularSheaf::new(cx, vec![n; s * t], maps)
    }

    /// The weighted least-squares section on the network: every sensor keeps
    /// its own copy of the state, links pull neighbouring copies together
    /// with strength `consensus`.
    pub fn estimate(&self, y: &Readings, consensus: f64) -> Result<NetworkEstimate> {
        let groups: Vec<Vec<usize>> = (0..self.sensors.len()).map(|s| vec![s]).collect();
        self.solve(y, &groups, &self.links, consensus, None)
    }

    /// Like [`estimate`](Self::estimate), ignoring the readings where
    /// `skip[s][n]` is true (e.g. those flagged as faulty).
    pub fn estimate_without(
        &self,
        y: &Readings,
        consensus: f64,
        skip: &[Vec<bool>],
    ) -> Result<NetworkEstimate> {
        let groups: Vec<Vec<usize>> = (0..self.sensors.len()).map(|s| vec![s]).collect();
        self.solve(y, &groups, &self.links, consensus, Some(skip))
    }

    /// The least-squares section with one copy of the state that sees every
    /// sensor: the centralised problem, a sheaf on a single line.
    pub fn estimate_centralised(&self, y: &Readings) -> Result<Vec<DVector<f64>>> {
        let all = vec![(0..self.sensors.len()).collect::<Vec<_>>()];
        Ok(self.solve(y, &all, &[], 0.0, None)?.states.swap_remove(0))
    }

    fn solve(
        &self,
        y: &Readings,
        groups: &[Vec<usize>],
        links: &[(usize, usize)],
        consensus: f64,
        skip: Option<&[Vec<bool>]>,
    ) -> Result<NetworkEstimate> {
        let t = y.first().map_or(0, Vec::len);
        self.check(y, t)?;
        if t < 2 {
            return Err(Error::Invalid("need at least two time steps".into()));
        }
        let (n, g) = (self.n(), groups.len());
        let cx = Self::complex(g, links, t)?;
        let id = DMatrix::<f64>::identity(n, n);
        let qi = self
            .q
            .clone()
            .try_inverse()
            .ok_or_else(|| Error::Singular("Q is singular".into()))?;
        let pi = self
            .prior_cov
            .clone()
            .try_inverse()
            .ok_or_else(|| Error::Singular("prior covariance is singular".into()))?;
        let w_time = &qi / g as f64;
        let w_link = &id * consensus;
        // edge terms: (tail map, head map, weight)
        let edge_terms: Vec<(&DMatrix<f64>, &DMatrix<f64>, &DMatrix<f64>)> = cx
            .edges()
            .iter()
            .map(|&(a, b)| {
                if b == a + g {
                    (&self.a, &id, &w_time)
                } else {
                    (&id, &id, &w_link)
                }
            })
            .collect();
        let mut pins = Vec::new();
        for k in 0..g {
            pins.push(Pin {
                vertex: k,
                map: id.clone(),
                value: self.prior_mean.clone(),
                weight: &pi / g as f64,
            });
        }
        for (k, members) in groups.iter().enumerate() {
            for &s in members {
                let sen = &self.sensors[s];
                let w = DMatrix::identity(sen.c.nrows(), sen.c.nrows()) / (sen.sigma * sen.sigma);
                for (time, reading) in y[s].iter().enumerate() {
                    let skipped = skip.is_some_and(|sk| sk[s][time]);
                    if let (Some(v), false) = (reading, skipped) {
                        pins.push(Pin {
                            vertex: time * g + k,
                            map: sen.c.clone(),
                            value: v.clone(),
                            weight: w.clone(),
                        });
                    }
                }
            }
        }
        let (k_mat, rhs) = assemble(&cx, n, &edge_terms, &pins);
        // precondition by each copy's own chain over time: solving it exactly
        // is a local smoother, so the iterations only spread agreement
        let chains: Vec<Vec<usize>> = (0..g)
            .map(|k| (0..t).map(|time| time * g + k).collect())
            .collect();
        let sol = chain_pcg(&k_mat, &rhs, &chains, n, 1e-12, 20 * g * t * n)?;
        let covariances = if g == 1 {
            chain_selected_inverse(&k_mat, &chains[0], n)?
        } else {
            Vec::new()
        };
        let x = |v: usize| DVector::from_column_slice(&sol.x.as_slice()[v * n..(v + 1) * n]);
        let states: Vec<Vec<DVector<f64>>> = (0..g)
            .map(|k| (0..t).map(|time| x(time * g + k)).collect())
            .collect();
        let mut residuals = vec![vec![0.0; t]; self.sensors.len()];
        for (k, members) in groups.iter().enumerate() {
            for &s in members {
                let sen = &self.sensors[s];
                for (time, reading) in y[s].iter().enumerate() {
                    if let Some(v) = reading {
                        residuals[s][time] = (&sen.c * &states[k][time] - v).norm() / sen.sigma;
                    }
                }
            }
        }
        let mut disagreement = vec![vec![0.0f64; t]; g];
        for &(a, b) in links {
            for time in 0..t {
                let d = (&states[a][time] - &states[b][time]).norm();
                disagreement[a][time] = disagreement[a][time].max(d);
                disagreement[b][time] = disagreement[b][time].max(d);
            }
        }
        Ok(NetworkEstimate {
            states,
            iterations: sol.iterations,
            residuals,
            disagreement,
            covariances,
        })
    }

    /// Fault scores by **leave-one-out consistency**. For each sensor, the
    /// section is fitted from every *other* sensor, and each of this sensor's
    /// readings is compared with its prediction `C x̂`, relative to the
    /// prediction's own uncertainty `V = C P Cᵀ + σ²I`, where `P` is the
    /// posterior covariance (a diagonal block of the inverse sheaf normal
    /// matrix). The score `√(eᵀ V⁻¹ e)` is about 1 for a healthy reading
    /// (a χ statistic) and large where the sensor disagrees with everyone
    /// else. This needs redundancy: the network must stay observable without
    /// any one sensor ([`unobservable_dimension`] of the others must be 0).
    ///
    /// Returns `scores[s][n]` (zero where there is no reading).
    pub fn fault_scores(&self, y: &Readings) -> Result<Vec<Vec<f64>>> {
        let t = y.first().map_or(0, Vec::len);
        self.check(y, t)?;
        let all = vec![(0..self.sensors.len()).collect::<Vec<_>>()];
        let mut scores = Vec::with_capacity(self.sensors.len());
        for (s, sen) in self.sensors.iter().enumerate() {
            let mut others = y.clone();
            others[s].iter_mut().for_each(|r| *r = None);
            let est = self.solve(&others, &all, &[], 0.0, None)?;
            let p = sen.c.nrows();
            let row = (0..t)
                .map(|n| {
                    let Some(v) = &y[s][n] else { return Ok(0.0) };
                    let e = v - &sen.c * &est.states[0][n];
                    let var = &sen.c * &est.covariances[n] * sen.c.transpose()
                        + DMatrix::<f64>::identity(p, p) * (sen.sigma * sen.sigma);
                    let vi = var
                        .try_inverse()
                        .ok_or_else(|| Error::Singular("prediction variance".into()))?;
                    Ok((e.transpose() * vi * &e)[(0, 0)].max(0.0).sqrt())
                })
                .collect::<Result<Vec<f64>>>()?;
            scores.push(row);
        }
        Ok(scores)
    }

    /// The classical reference: a Kalman filter over all readings followed by
    /// the Rauch–Tung–Striebel backward pass. Returns the smoothed means.
    pub fn rts(&self, y: &Readings) -> Result<Vec<DVector<f64>>> {
        let t = y.first().map_or(0, Vec::len);
        self.check(y, t)?;
        let n = self.n();
        let mut xf = Vec::with_capacity(t);
        let mut pf = Vec::with_capacity(t);
        let mut xp = Vec::with_capacity(t);
        let mut pp = Vec::with_capacity(t);
        let (mut x, mut p) = (self.prior_mean.clone(), self.prior_cov.clone());
        for time in 0..t {
            xp.push(x.clone());
            pp.push(p.clone());
            for (sen, readings) in self.sensors.iter().zip(y) {
                if let Some(v) = &readings[time] {
                    let r =
                        DMatrix::identity(sen.c.nrows(), sen.c.nrows()) * (sen.sigma * sen.sigma);
                    let s_cov = &sen.c * &p * sen.c.transpose() + r;
                    let k = &p
                        * sen.c.transpose()
                        * s_cov
                            .try_inverse()
                            .ok_or_else(|| Error::Singular("innovation covariance".into()))?;
                    x = &x + &k * (v - &sen.c * &x);
                    p = (DMatrix::identity(n, n) - &k * &sen.c) * &p;
                }
            }
            xf.push(x.clone());
            pf.push(p.clone());
            x = &self.a * &x;
            p = &self.a * &p * self.a.transpose() + &self.q;
        }
        let mut xs = xf.clone();
        for time in (0..t - 1).rev() {
            let pinv = pp[time + 1]
                .clone()
                .try_inverse()
                .ok_or_else(|| Error::Singular("predicted covariance".into()))?;
            let gain = &pf[time] * self.a.transpose() * pinv;
            xs[time] = &xf[time] + gain * (&xs[time + 1] - &xp[time + 1]);
        }
        Ok(xs)
    }
}

/// Assembles the normal equations `K c = r` of a weighted least-squares
/// section: `K = Σ_e δ_eᵀ W_e δ_e + Σ_pins Mᵀ W M` (a weighted sheaf Laplacian
/// plus pin terms), in sparse form, block by block.
fn assemble(
    cx: &Complex,
    n: usize,
    edges: &[(&DMatrix<f64>, &DMatrix<f64>, &DMatrix<f64>)],
    pins: &[Pin],
) -> (Csr, DVector<f64>) {
    let dim = cx.n_vertices() * n;
    let mut trip = Vec::new();
    let mut add = |r: usize, c: usize, b: &DMatrix<f64>, sign: f64| {
        for i in 0..b.nrows() {
            for j in 0..b.ncols() {
                trip.push((r * n + i, c * n + j, sign * b[(i, j)]));
            }
        }
    };
    for (&(t, h), (tm, hm, w)) in cx.edges().iter().zip(edges) {
        let wt = *w * *tm;
        let wh = *w * *hm;
        add(h, h, &(hm.transpose() * &wh), 1.0);
        add(t, t, &(tm.transpose() * &wt), 1.0);
        add(h, t, &(hm.transpose() * &wt), -1.0);
        add(t, h, &(tm.transpose() * &wh), -1.0);
    }
    let mut rhs = DVector::zeros(dim);
    for p in pins {
        let mtw = p.map.transpose() * &p.weight;
        add(p.vertex, p.vertex, &(&mtw * &p.map), 1.0);
        let r = &mtw * &p.value;
        let mut seg = rhs.rows_mut(p.vertex * n, n);
        seg += r;
    }
    (Csr::from_triplets(dim, dim, trip), rhs)
}

/// The dimension of the unobservable subspace of `(A, C₁, …, C_k)`, computed
/// sheaf-theoretically: the sections over a line of `t ≥ N` samples (state
/// stalks, dynamics on the edges) that every sensor reads as zero.
pub fn unobservable_dimension(a: &DMatrix<f64>, cs: &[&DMatrix<f64>], t: usize) -> Result<usize> {
    let n = a.nrows();
    let t = t.max(n);
    let line = Complex::line(t);
    let sheaf = CellularSheaf::uniform(line, vec![n; t], a.clone(), DMatrix::identity(n, n))?;
    let delta = sheaf.coboundary();
    let p: usize = cs.iter().map(|c| c.nrows()).sum();
    let mut m = DMatrix::zeros(delta.nrows() + p * t, n * t);
    m.view_mut((0, 0), delta.shape()).copy_from(&delta);
    let mut r = delta.nrows();
    for v in 0..t {
        for c in cs {
            m.view_mut((r, v * n), c.shape()).copy_from(c);
            r += c.nrows();
        }
    }
    let svd = Svd::new(&m);
    Ok(n * t - svd.rank(svd.default_tol()))
}

/// The classical answer for comparison: `N − rank [C; CA; …; CA^{N−1}]`.
pub fn unobservable_dimension_classical(a: &DMatrix<f64>, cs: &[&DMatrix<f64>]) -> usize {
    let n = a.nrows();
    let p: usize = cs.iter().map(|c| c.nrows()).sum();
    let mut o = DMatrix::zeros(p * n, n);
    let mut ak = DMatrix::<f64>::identity(n, n);
    for k in 0..n {
        let mut r = k * p;
        for c in cs {
            o.view_mut((r, 0), (c.nrows(), n)).copy_from(&(*c * &ak));
            r += c.nrows();
        }
        ak = a * ak;
    }
    let svd = Svd::new(&o);
    n - svd.rank(svd.default_tol())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prng::SplitMix64;

    fn cv_model(dt: f64) -> (DMatrix<f64>, DMatrix<f64>) {
        let a = DMatrix::from_row_slice(
            4,
            4,
            &[
                1.0, dt, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, dt, 0.0, 0.0, 0.0, 1.0,
            ],
        );
        let q1 =
            DMatrix::from_row_slice(2, 2, &[dt.powi(3) / 3.0, dt * dt / 2.0, dt * dt / 2.0, dt]);
        let mut q = DMatrix::zeros(4, 4);
        q.view_mut((0, 0), (2, 2)).copy_from(&q1);
        q.view_mut((2, 2), (2, 2)).copy_from(&q1);
        (a, q * 0.5)
    }

    fn network() -> SensorNetwork {
        let (a, q) = cv_model(0.1);
        let row = |v: [f64; 4]| DMatrix::from_row_slice(1, 4, &v);
        SensorNetwork {
            a,
            q,
            prior_mean: DVector::zeros(4),
            prior_cov: DMatrix::identity(4, 4) * 100.0,
            sensors: vec![
                Sensor {
                    name: "x".into(),
                    c: row([1.0, 0.0, 0.0, 0.0]),
                    sigma: 0.5,
                },
                Sensor {
                    name: "y".into(),
                    c: row([0.0, 0.0, 1.0, 0.0]),
                    sigma: 0.5,
                },
                Sensor {
                    name: "x+y".into(),
                    c: row([1.0, 0.0, 1.0, 0.0]),
                    sigma: 0.7,
                },
            ],
            links: vec![(0, 1), (1, 2), (2, 0)],
        }
    }

    fn readings(net: &SensorNetwork, t: usize) -> Readings {
        let mut rng = SplitMix64::new(9);
        let mut x = DVector::from_vec(vec![0.0, 1.0, 0.0, -0.5]);
        let mut y = vec![Vec::new(); net.sensors.len()];
        for _ in 0..t {
            for (s, sen) in net.sensors.iter().enumerate() {
                y[s].push(Some(
                    &sen.c * &x + DVector::from_fn(1, |_, _| sen.sigma * rng.gaussian()),
                ));
            }
            x = &net.a * x + DVector::from_fn(4, |_, _| 0.05 * rng.gaussian());
        }
        y
    }

    #[test]
    fn centralised_section_is_the_rts_smoother() {
        let net = network();
        let y = readings(&net, 60);
        let sheaf = net.estimate_centralised(&y).unwrap();
        let rts = net.rts(&y).unwrap();
        let err = sheaf
            .iter()
            .zip(&rts)
            .map(|(a, b)| (a - b).amax())
            .fold(0.0, f64::max);
        assert!(err < 1e-8, "{err}");
    }

    #[test]
    fn distributed_section_approaches_rts_as_consensus_tightens() {
        let net = network();
        let y = readings(&net, 40);
        let rts = net.rts(&y).unwrap();
        let gap = |lambda: f64| {
            let e = net.estimate(&y, lambda).unwrap();
            e.states
                .iter()
                .flat_map(|c| c.iter().zip(&rts).map(|(a, b)| (a - b).amax()))
                .fold(0.0, f64::max)
        };
        let (g1, g2) = (gap(10.0), gap(1000.0));
        assert!(g2 < g1 / 20.0 && g2 < 0.05, "{g1} {g2}");
    }

    #[test]
    fn network_cohomology_is_n_copies_of_the_graph() {
        let net = network();
        let t = 4;
        let s = net.sheaf(t).unwrap();
        let (h0, h1) = s.cohomology();
        // product graph: V = 3·4, E = 3·3 (time) + 3·4 (links), β₁ = E − V + 1
        let beta1 = 9 + 12 - 12 + 1;
        assert_eq!((h0, h1), (4, 4 * beta1));
    }

    #[test]
    fn observability_from_sections_matches_the_classical_test() {
        let net = network();
        let c: Vec<&DMatrix<f64>> = net.sensors.iter().map(|s| &s.c).collect();
        for subset in [
            vec![0],
            vec![1],
            vec![2],
            vec![0, 1],
            vec![0, 2],
            vec![0, 1, 2],
        ] {
            let cs: Vec<&DMatrix<f64>> = subset.iter().map(|&k| c[k]).collect();
            assert_eq!(
                unobservable_dimension(&net.a, &cs, 8).unwrap(),
                unobservable_dimension_classical(&net.a, &cs),
                "{subset:?}"
            );
        }
        assert_eq!(unobservable_dimension_classical(&net.a, &[c[0]]), 2);
        assert_eq!(unobservable_dimension_classical(&net.a, &[c[0], c[1]]), 0);
    }
}
