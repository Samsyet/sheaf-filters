# sheaf-filters

[![CI](https://github.com/Samsyet/sheaf-filters/actions/workflows/ci.yml/badge.svg)](https://github.com/Samsyet/sheaf-filters/actions/workflows/ci.yml)

This started as my project for the Digital Signal Processing course (Aug - Dec 2025), which I first did in MATLAB. This repo is the Rust version I wrote afterwards, with a lot more added.

Digital filters written as cellular sheaves. The starting point was G. Essl's paper *Topological IIR Filters Over Simplicial Topologies via Sheaves* (IEEE Signal Processing Letters, 2020), and then I kept extending it: irregular sampling, periodic signals, finding corrupted samples, sensor networks, a heartbeat detector tested on real ECG data, and a fixed-point version that runs on a microcontroller.

![Interactive demo](figures/demo.gif)

## The idea

A digital filter keeps some memory (its state) and updates it once per sample. Normally you write that as a loop. Here it's written as a graph instead:

- put a vertex at every sample time and join neighbouring samples with an edge
- at each vertex store the state and the input at that time
- each edge has a rule the two ends have to satisfy: the state on the right is what the filter makes from the state and input on the left

Assigning values to every vertex so that every edge's rule holds is a *global section* of the sheaf. The global sections are exactly the possible input/output recordings of the filter. So instead of running the filter you can ask questions about the graph, and a lot of things become linear algebra:

- uneven sample spacing just means each edge gets its own rule
- bending the line into a loop gives periodic signals, and whether the periodic response is unique (resonance) comes out of the cohomology
- if a recorded signal breaks a few edge rules, those edges tell you where the glitches are

## What's in here

**Paper correction.** Two of the output maps in the paper (eq. 14 and 19) are the FIR map reused, and once the filter has feedback they don't give the paper's own difference equations. The `b0` tap has to multiply the internal sample `w = x - sum(a_j x_{N-j})`, not the raw input. I worked out the corrected map and a property test checks it on random filters. The paper's main construction is fine. `cargo run --release --example paper_erratum` shows the error with and without the fix.

**Checked against the normal difference equation.** 2000 random stable filters (order 1 to 8): the sheaf versions (Essl's, direct form II, transposed DF-II, random state bases, and solving the whole graph at once) all match within 5e-13 (2.6e-10 for random bases).

**Irregular sampling.** A continuous-time Butterworth filter discretised separately on every edge with that edge's time step. Matches an RK4 reference to 4e-12, while pretending the samples are evenly spaced is off by 1.7.

**Loops.** On a cycle of P samples a section is a periodic signal. The gains read off them match the frequency response, and an undamped oscillator with period 8 resonates on a loop of 8 but not 9.

**Fault finding.** With three glitches put into a recorded input/output and an unknown starting state, an L1 fit of the section finds all three, tells whether each hit the input or the output, and gets their size.

**Real ECG (MIT-BIH Arrhythmia Database).** A Pan-Tompkins heartbeat detector where every filter (band-pass, derivative, moving average) is a sheaf. `src/wfdb.rs` reads the PhysioNet file formats directly. Scored on all 48 full recordings with EC57's 150 ms matching window (ventricular flutter in record 207 left out), 109,494 beats: sensitivity 99.70 %, positive predictivity 99.91 %, which is in line with published results for this algorithm. `noise_stress` tests it with real electrode noise added.

**Sensor networks.** Several sensors over time as one sheaf on sensors x time. The least-squares section matches the Kalman (RTS) smoother to 1e-11, and the sheaf also tells you if the system is observable and which sensor is biased.

**Microcontroller.** `embedded/sheaf-q31` is the heartbeat detector in 32-bit fixed point, `no_std`, no heap, no floats. The build script computes the filter matrices with the main library and stores them as constants. It gets 99.73 % / 99.88 % on the database, about the same as the float version. `embedded/firmware` runs it on an emulated Cortex-M3 (QEMU, LM3S6965) and CI checks it matches the host output exactly.

**Web demo.** `web/` is the library compiled to WebAssembly: drag poles and zeros and watch everything update.

## Layout

```text
src/
  complex.rs, sheaf.rs        graphs, sheaves, coboundary, cohomology, Laplacian
  lti.rs, realization.rs      normal filters and state-space realizations to compare against
  filter_sheaf.rs             the filter sheaves and solving for sections
  irregular.rs, periodic.rs, fault.rs, network.rs
  wfdb.rs, qrs.rs             ECG reading and the heartbeat detector
  sparse.rs, linalg.rs        CG solver, SVD
examples/                     one example per result above
tests/                        unit, property and real-data tests
embedded/                     fixed-point library and Cortex-M3 firmware
web/                          WebAssembly demo
data/                         download script and short ECG excerpts
```

## Running

Needs a recent stable Rust (last tested on 1.97).

```bash
cargo test --workspace --release
cargo run --release --example verify
cargo run --release --example paper_erratum
cargo run --release --example irregular      # also: periodic, fault, network, real_world

data/fetch.sh                                # downloads MIT-BIH from PhysioNet (~110 MB)
cargo run --release --example mitdb
cargo run --release -p sheaf-q31 --example mitdb_q31

embedded/check.sh                            # needs thumbv7m-none-eabi and qemu-system-arm

web/build.sh && cd web && python3 -m http.server   # then open localhost:8000
```

## References

Where the main ideas and methods come from:

Sheaves and topological filters
- G. Essl, "Topological IIR Filters Over Simplicial Topologies via Sheaves," IEEE Signal Processing Letters 27, 2020. (the construction this repo implements and corrects)
- M. Robinson, *Topological Signal Processing*, Springer, 2014. (cellular sheaves for signals, the FIR sheaf)
- J. Hansen and R. Ghrist, "Toward a spectral theory of cellular sheaves," J. Appl. Comput. Topology 3, 2019. (sheaf Laplacian)

Filters
- A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010. (direct form II, transposed forms, bilinear transform, Butterworth design)
- R. Bristow-Johnson, "Audio EQ Cookbook." (the RBJ biquads in `lti.rs`)

Numerical methods
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., 2013. (matrix exponential by scaling and squaring with Padé, Alg. 11.3.1; Jacobi SVD)
- C. F. Van Loan, "Computing integrals involving the matrix exponential," IEEE Trans. Automatic Control 23, 1978. (exact per-edge discretisation for irregular sampling)
- M. R. Hestenes, "Inversion of matrices by biorthogonalization and related results," J. SIAM 6, 1958. (one-sided Jacobi SVD)
- Iteratively reweighted least squares for the L1 fit used in fault finding, see e.g. Å. Björck, *Numerical Methods for Least Squares Problems*, SIAM, 1996.
- Conjugate gradients with a block-Jacobi preconditioner for the network solve, see Golub and Van Loan above.

Estimation
- H. E. Rauch, F. Tung and C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems," AIAA Journal 3, 1965. (RTS smoother the network sheaf is compared against)

ECG
- J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," IEEE Trans. Biomedical Engineering 32, 1985. (the heartbeat detector)
- ANSI/AAMI EC57, *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms*. (scoring rules)
- G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Eng. Med. Biol. 20, 2001.
- G. B. Moody, W. E. Muldrow and R. G. Mark, "A noise stress test for arrhythmia detectors," Computers in Cardiology 11, 1984. (`noise_stress` example)
- A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," Circulation 101, 2000.

## License

Code: MIT. ECG data in `data/excerpt/` and the web demo: PhysioNet, ODC-By 1.0 (see `data/README.md`).
