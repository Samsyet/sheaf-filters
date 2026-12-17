//! A thin C-ABI layer over `sheaf-filters` for the browser demo.
//!
//! No `wasm-bindgen`: the page writes arguments into an input buffer of
//! `f64`s (`in_reserve`), calls one compute function, and reads the result
//! from an output buffer (`out_ptr`, `out_len`). Every compute function
//! returns 0 on success and 1 on error, with the message in `err_ptr`/`err_len`.
//! All numbers on the page come from the same library code the tests check.

use nalgebra::DVector;
use sheaf_filters::fault::locate_faults;
use sheaf_filters::irregular::ContinuousSystem;
use sheaf_filters::periodic::{cycle_cohomology, has_unique_periodic_response, periodic_gains};
use sheaf_filters::prng::SplitMix64;
use sheaf_filters::{Complex, Lti, PaperOutputMap, StateSpace, TopologicalFilter};
use std::cell::RefCell;

thread_local! {
    static IN: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static OUT: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static ERR: RefCell<String> = const { RefCell::new(String::new()) };
}

type R<T> = Result<T, String>;

/// Makes room for `n` input values and returns where to write them.
#[unsafe(no_mangle)]
pub extern "C" fn in_reserve(n: usize) -> *mut f64 {
    IN.with(|b| {
        let mut b = b.borrow_mut();
        b.clear();
        b.resize(n, 0.0);
        b.as_mut_ptr()
    })
}

/// Address of the last result.
#[unsafe(no_mangle)]
pub extern "C" fn out_ptr() -> *const f64 {
    OUT.with(|b| b.borrow().as_ptr())
}

/// Length of the last result.
#[unsafe(no_mangle)]
pub extern "C" fn out_len() -> usize {
    OUT.with(|b| b.borrow().len())
}

/// Address of the last error message (UTF-8).
#[unsafe(no_mangle)]
pub extern "C" fn err_ptr() -> *const u8 {
    ERR.with(|e| e.borrow().as_ptr())
}

/// Length of the last error message.
#[unsafe(no_mangle)]
pub extern "C" fn err_len() -> usize {
    ERR.with(|e| e.borrow().len())
}

fn input() -> Vec<f64> {
    IN.with(|b| b.borrow().clone())
}

fn finish(r: R<Vec<f64>>) -> i32 {
    match r {
        Ok(v) => {
            OUT.with(|b| *b.borrow_mut() = v);
            0
        }
        Err(e) => {
            ERR.with(|m| *m.borrow_mut() = e);
            1
        }
    }
}

fn read_filter(buf: &[f64], nb: usize, na: usize) -> R<Lti> {
    if buf.len() < nb + na {
        return Err("input buffer too short".into());
    }
    Lti::new(&buf[..nb], &buf[nb..nb + na]).map_err(|e| e.to_string())
}

fn test_signal(kind: u32, len: usize) -> Vec<f64> {
    let mut rng = SplitMix64::new(7);
    (0..len)
        .map(|t| match kind {
            0 => f64::from(t == 0),
            1 => 1.0,
            2 => rng.gaussian() * 0.5,
            _ => {
                if (t / 8) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            }
        })
        .collect()
}

/// Runs a filter three ways on a test signal.
///
/// Input: `b (nb) ‖ a (na)`. `kind`: 0 impulse, 1 step, 2 noise, 3 square wave.
/// Output: `[N, stable, consistency_radius, u (len), reference (len),
/// sheaf corrected (len), sheaf as printed (len), stalks (len·(N+1))]`.
#[unsafe(no_mangle)]
pub extern "C" fn filter_run(nb: usize, na: usize, len: usize, kind: u32) -> i32 {
    finish((|| {
        let f = read_filter(&input(), nb, na)?;
        let n = f.order();
        if n == 0 || len < 2 {
            return Err("need order ≥ 1 and at least 2 samples".into());
        }
        let u = test_signal(kind, len);
        let reference = f.filter(&u);
        let run = |m| -> R<_> {
            let tf = TopologicalFilter::essl_iir(&f, len, m).map_err(|e| e.to_string())?;
            let (c, y) = tf
                .run_on_line(&u, &DVector::zeros(n))
                .map_err(|e| e.to_string())?;
            let radius = tf.sheaf().consistency_radius(&c);
            Ok((c, y, radius))
        };
        let (c, corrected, radius) = run(PaperOutputMap::Corrected)?;
        let (_, printed, _) = run(PaperOutputMap::AsPrintedEq19)?;
        let mut out = vec![n as f64, f64::from(u8::from(f.is_stable())), radius];
        out.extend(&u);
        out.extend(&reference);
        out.extend(&corrected);
        out.extend(&printed);
        out.extend(c.iter());
        Ok(out)
    })())
}

/// Magnitude response `|H(e^{jω})|` at `npts` points on `[0, π]`.
#[unsafe(no_mangle)]
pub extern "C" fn freq(nb: usize, na: usize, npts: usize) -> i32 {
    finish((|| {
        let f = read_filter(&input(), nb, na)?;
        Ok((0..npts)
            .map(|i| {
                let w = std::f64::consts::PI * i as f64 / (npts.max(2) - 1) as f64;
                f.frequency_response(w).norm()
            })
            .collect())
    })())
}

/// The filter on the cycle complex `C_p`.
///
/// Output: `[unique, nullity, dim H0, dim H1, gains (p/2 + 1)]`.
#[unsafe(no_mangle)]
pub extern "C" fn loop_analysis(nb: usize, na: usize, p: usize) -> i32 {
    finish((|| {
        let f = read_filter(&input(), nb, na)?;
        if f.order() == 0 || !(2..=48).contains(&p) {
            return Err("need order ≥ 1 and 2 ≤ P ≤ 48".into());
        }
        let ss = StateSpace::direct_form_ii(&f);
        let unique = has_unique_periodic_response(&ss, p);
        let (gains, nullity) = periodic_gains(&ss, p).map_err(|e| e.to_string())?;
        let (h0, h1) = cycle_cohomology(&ss, p);
        let mut out = vec![
            f64::from(u8::from(unique)),
            nullity as f64,
            h0 as f64,
            h1 as f64,
        ];
        out.extend(gains);
        Ok(out)
    })())
}

/// Continuous-time Butterworth low-pass on irregular sample times.
///
/// `burst` ∈ [0, 1] is the probability of a long gap. Output:
/// `[n, F, err_sheaf, err_uniform, times (n), u (n), sheaf (n), uniform (n),
/// fine_t (F), fine_y (F)]`.
#[unsafe(no_mangle)]
pub extern "C" fn irregular(cutoff_hz: f64, burst: f64, seed: u32, duration: f64) -> i32 {
    finish((|| {
        if !(cutoff_hz > 0.0 && duration > 0.0) {
            return Err("cutoff and duration must be positive".into());
        }
        let sys = ContinuousSystem::butterworth2(2.0 * std::f64::consts::PI * cutoff_hz);
        let mut rng = SplitMix64::new(u64::from(seed));
        let mut times = vec![0.0];
        while *times.last().unwrap() < duration && times.len() < 400 {
            let dt = if rng.uniform() < burst {
                rng.range(0.15, 0.45)
            } else {
                rng.range(0.01, 0.05)
            };
            times.push(times.last().unwrap() + dt);
        }
        let signal = |t: f64| {
            (2.0 * std::f64::consts::PI * 0.6 * t).sin()
                + if (t / 2.0).fract() < 0.5 { 0.6 } else { -0.6 }
        };
        let u: Vec<f64> = times.iter().map(|&t| signal(t)).collect();
        let n = times.len();
        let tf = sys.sheaf_on_times(&times).map_err(|e| e.to_string())?;
        let y = tf
            .run_on_line(&u, &DVector::zeros(2))
            .map_err(|e| e.to_string())?
            .1;
        let mean_dt = (times[n - 1] - times[0]) / (n - 1) as f64;
        let (a, b) = sys.zoh(mean_dt);
        let ss = StateSpace::new(a, b, sys.c.clone(), sys.d).map_err(|e| e.to_string())?;
        let naive = TopologicalFilter::from_state_space(Complex::line(n), &ss)
            .and_then(|f| f.run_on_line(&u, &DVector::zeros(2)))
            .map_err(|e| e.to_string())?
            .1;
        let truth = sys.rk4_held(&times, &u, 200);
        let err = |v: &[f64]| {
            v.iter()
                .zip(&truth)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0, f64::max)
        };
        let steps = 12;
        let mut fine_t = Vec::new();
        let mut fine_u = Vec::new();
        for k in 0..n - 1 {
            for j in 0..steps {
                fine_t.push(times[k] + (times[k + 1] - times[k]) * j as f64 / steps as f64);
                fine_u.push(u[k]);
            }
        }
        fine_t.push(times[n - 1]);
        fine_u.push(u[n - 1]);
        let fine_y = sys.rk4_held(&fine_t, &fine_u, 20);
        let mut out = vec![n as f64, fine_t.len() as f64, err(&y), err(&naive)];
        for v in [&times, &u, &y, &naive, &fine_t, &fine_y] {
            out.extend(v.iter());
        }
        Ok(out)
    })())
}

/// Fault localisation on a measured input/output record.
///
/// Input: `b (nb) ‖ a (na) ‖ faults (3·nf: sample, channel 0=input 1=output, size)`.
/// Output: `[u_meas, y_meas, fitted_y, residual_u, residual_y]`, each `len`.
#[unsafe(no_mangle)]
pub extern "C" fn faults(nb: usize, na: usize, len: usize, nf: usize, threshold: f64) -> i32 {
    finish((|| {
        let buf = input();
        let f = read_filter(&buf, nb, na)?;
        if f.order() == 0 || len < 4 {
            return Err("need order ≥ 1 and at least 4 samples".into());
        }
        let list = buf
            .get(nb + na..nb + na + 3 * nf)
            .ok_or("fault list too short")?;
        let ss = StateSpace::direct_form_ii(&f);
        let mut rng = SplitMix64::new(5);
        let u: Vec<f64> = (0..len)
            .map(|t| {
                (0.21 * t as f64).sin() + 0.6 * (0.037 * t as f64).cos() + 0.3 * rng.gaussian()
            })
            .collect();
        let x0 = DVector::from_fn(f.order(), |k, _| 0.5 * (k as f64 + 1.0).cos());
        let y = ss.simulate(&u, &x0);
        let mut u_meas: Vec<f64> = u.iter().map(|v| v + 1e-3 * rng.gaussian()).collect();
        let mut y_meas: Vec<f64> = y.iter().map(|v| v + 1e-3 * rng.gaussian()).collect();
        for fault in list.chunks(3) {
            let t = fault[0] as usize;
            if t < len {
                if fault[1] > 0.5 {
                    y_meas[t] += fault[2];
                } else {
                    u_meas[t] += fault[2];
                }
            }
        }
        let tf = TopologicalFilter::from_state_space(Complex::line(len), &ss)
            .map_err(|e| e.to_string())?;
        let rep = locate_faults(&tf, &u_meas, &y_meas, 40, threshold).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(5 * len);
        for v in [
            &u_meas,
            &y_meas,
            &rep.fitted_outputs,
            &rep.input_residuals,
            &rep.output_residuals,
        ] {
            out.extend(v.iter());
        }
        Ok(out)
    })())
}

/// ECG clean-up. Output: `[n, fs, rms_recorded, rms_cleaned, one_sheaf_vs_sections,
/// stalk_dim, recorded (n), cleaned (n), truth (n)]` (truth has its mean removed).
#[unsafe(no_mangle)]
pub extern "C" fn ecg_demo(seconds: f64, hum_hz: f64, seed: u32) -> i32 {
    use sheaf_filters::applications::{clean_ecg, ecg_chain, synthetic_ecg};
    finish((|| {
        let fs = 500.0;
        if !(2.0..=30.0).contains(&seconds) {
            return Err("duration must be 2–30 s".into());
        }
        let (clean, rec) = synthetic_ecg(fs, seconds, hum_hz, u64::from(seed));
        let chain = ecg_chain(fs, hum_hz).map_err(|e| e.to_string())?;
        let ss = StateSpace::cascade(&chain).map_err(|e| e.to_string())?;
        let one = sheaf_filters::applications::stream_in_blocks(&ss, &rec, 4096)
            .map_err(|e| e.to_string())?;
        let mut seq = rec.clone();
        for s in &chain {
            seq = s.filter(&seq);
        }
        let agree = one
            .iter()
            .zip(&seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let out = clean_ecg(&rec, fs, hum_hz).map_err(|e| e.to_string())?;
        let mean = clean.iter().sum::<f64>() / clean.len() as f64;
        let truth: Vec<f64> = clean.iter().map(|v| v - mean).collect();
        let edge = (fs as usize).min(rec.len() / 4);
        let rms = |v: &[f64]| {
            let d: Vec<f64> = v.iter().zip(&truth).map(|(a, b)| a - b).collect();
            let m = &d[edge..d.len() - edge];
            (m.iter().map(|x| x * x).sum::<f64>() / m.len() as f64).sqrt()
        };
        let mut o = vec![
            rec.len() as f64,
            fs,
            rms(&rec),
            rms(&out),
            agree,
            (ss.order() + 1) as f64,
        ];
        o.extend(&rec);
        o.extend(&out);
        o.extend(&truth);
        Ok(o)
    })())
}

/// Keypad tones. Input: key characters as code points. Output:
/// `[decoded_len, frames, signal_len, decoded codes…, energies (8·frames), signal…]`.
#[unsafe(no_mangle)]
pub extern "C" fn dtmf_demo(n_keys: usize, snr_db: f64, seed: u32) -> i32 {
    use sheaf_filters::applications::{dtmf_decode, dtmf_signal};
    finish((|| {
        let buf = input();
        let keys: String = buf
            .iter()
            .take(n_keys)
            .filter_map(|&c| char::from_u32(c as u32))
            .collect();
        if keys.is_empty() || keys.len() > 16 {
            return Err("type 1 to 16 keys".into());
        }
        let fs = 8000.0;
        let x = dtmf_signal(&keys, fs, snr_db, u64::from(seed)).map_err(|e| e.to_string())?;
        let r = dtmf_decode(&x, fs).map_err(|e| e.to_string())?;
        let frames = r.energies.first().map_or(0, Vec::len);
        let mut o = vec![r.keys.chars().count() as f64, frames as f64, x.len() as f64];
        o.extend(r.keys.chars().map(|c| f64::from(c as u32)));
        for band in &r.energies {
            o.extend(band);
        }
        o.extend(&x);
        Ok(o)
    })())
}

/// Filters audio samples through a sheaf, streamed in blocks.
/// Input: `b (nb) ‖ a (na) ‖ samples (n)` when `preset` is 0 (the page's own
/// filter); otherwise the samples alone and `preset` picks a design at `fs`:
/// 1 telephone band 300–3400 Hz, 2 muffled (low-pass 800 Hz),
/// 3 tinny (high-pass 1500 Hz), 4 hum removal (notches at 50/100/150 Hz).
#[unsafe(no_mangle)]
pub extern "C" fn audio_filter(nb: usize, na: usize, n: usize, preset: u32, fs: f64) -> i32 {
    use sheaf_filters::lti::Biquad;
    finish((|| {
        let buf = input();
        let (sections, start) = match preset {
            0 => (vec![read_filter(&buf, nb, na)?], nb + na),
            1 => {
                let mut s = Lti::butterworth(4, 300.0 / fs, true).map_err(|e| e.to_string())?;
                s.extend(Lti::butterworth(4, 3400.0 / fs, false).map_err(|e| e.to_string())?);
                (s, 0)
            }
            2 => (
                Lti::butterworth(4, 800.0 / fs, false).map_err(|e| e.to_string())?,
                0,
            ),
            3 => (
                Lti::butterworth(4, 1500.0 / fs, true).map_err(|e| e.to_string())?,
                0,
            ),
            _ => (
                [50.0, 100.0, 150.0]
                    .iter()
                    .map(|f| Lti::biquad(Biquad::Notch, f / fs, 8.0))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?,
                0,
            ),
        };
        let x = buf.get(start..start + n).ok_or("sample buffer too short")?;
        let ss = StateSpace::cascade(&sections).map_err(|e| e.to_string())?;
        if ss.order() == 0 {
            return Ok(x.iter().map(|v| v * ss.d).collect());
        }
        sheaf_filters::applications::stream_in_blocks(&ss, x, 4096).map_err(|e| e.to_string())
    })())
}

/// Real ECG: 30 s of MIT-BIH record 100 or 119 (`record` 0 or 1) plus real
/// NSTDB noise (`noise` 0 none, 1 baseline wander, 2 muscle, 3 electrode
/// motion) at `snr_db`, cleaned by one sheaf (zero-phase) and searched for
/// beats by the sheaf detector. Output: `[n, fs, n_refs, n_dets, tp, fn, fp,
/// stalk_dim, noisy (n), cleaned (n), refs…, dets…]`.
#[unsafe(no_mangle)]
pub extern "C" fn real_ecg(record: u32, noise: u32, snr_db: f64) -> i32 {
    use sheaf_filters::applications::ecg_chain;
    use sheaf_filters::qrs::{detect_qrs, score, zero_phase};
    fn signal(b: &[u8]) -> Vec<f64> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| f64::from(i16::from_le_bytes([c[0], c[1]])) / 200.0)
            .collect()
    }
    finish((|| {
        let (x, beats) = match record {
            0 => (
                signal(include_bytes!("../../../data/excerpt/100.i16")),
                include_str!("../../../data/excerpt/100.beats"),
            ),
            _ => (
                signal(include_bytes!("../../../data/excerpt/119.i16")),
                include_str!("../../../data/excerpt/119.beats"),
            ),
        };
        let refs: Vec<usize> = beats
            .lines()
            .filter_map(|l| l.split_whitespace().next()?.parse().ok())
            .collect();
        let fs = 360.0;
        let noisy: Vec<f64> = if noise == 0 {
            x.clone()
        } else {
            let nz = signal(match noise {
                1 => include_bytes!("../../../data/excerpt/bw.i16").as_slice(),
                2 => include_bytes!("../../../data/excerpt/ma.i16").as_slice(),
                _ => include_bytes!("../../../data/excerpt/em.i16").as_slice(),
            });
            // NSTDB convention: S = A²/8 for the median peak-to-peak QRS
            // amplitude A, N = mean square of the mean-removed noise
            let h = 18;
            let mut amps: Vec<f64> = refs
                .iter()
                .filter(|&&b| b >= h && b + h < x.len())
                .map(|&b| {
                    let w = &x[b - h..b + h];
                    w.iter().copied().fold(f64::MIN, f64::max)
                        - w.iter().copied().fold(f64::MAX, f64::min)
                })
                .collect();
            amps.sort_by(f64::total_cmp);
            let a = amps.get(amps.len() / 2).copied().unwrap_or(1.0);
            let m = nz.iter().sum::<f64>() / nz.len() as f64;
            let p = nz.iter().map(|v| (v - m).powi(2)).sum::<f64>() / nz.len() as f64;
            let k = (a * a / 8.0 / (p * 10f64.powf(snr_db / 10.0))).sqrt();
            x.iter().zip(&nz).map(|(s, n)| s + k * (n - m)).collect()
        };
        let chain = ecg_chain(fs, 60.0).map_err(|e| e.to_string())?;
        let ss = StateSpace::cascade(&chain).map_err(|e| e.to_string())?;
        let cleaned = zero_phase(&ss, &noisy).map_err(|e| e.to_string())?;
        let dets = detect_qrs(&noisy, fs).map_err(|e| e.to_string())?.beats;
        let s = score(&refs, &dets, 54);
        let mut o = vec![
            noisy.len() as f64,
            fs,
            refs.len() as f64,
            dets.len() as f64,
            s.tp as f64,
            s.fn_ as f64,
            s.fp as f64,
            (ss.order() + 1) as f64,
        ];
        o.extend(&noisy);
        o.extend(&cleaned);
        o.extend(refs.iter().map(|&r| r as f64));
        o.extend(dets.iter().map(|&r| r as f64));
        Ok(o)
    })())
}
