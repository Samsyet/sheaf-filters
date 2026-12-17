# sheaf-filters

**Digital filters as cellular sheaves, in Rust.** This crate implements G. Essl's
*Topological IIR Filters Over Simplicial Topologies via Sheaves* (IEEE Signal
Processing Letters 27, 2020), checks it against classical DSP, corrects two of
its output maps, and extends it to irregular sampling, loops and fault
detection.

![Impulse response with the paper's printed output map vs the corrected one](figures/paper_erratum.svg)

**Interactive demo:** `web/` is a single page that runs this library compiled
to WebAssembly. You drag poles and zeros and watch the sections, the loop
analysis, fault finding, irregular sampling and real-world filtering update live.
Run it with `web/build.sh && cd web && python3 -m http.server`, then open
<http://localhost:8000>.

## The idea in one paragraph

Put a vertex at every sample instant and an edge between consecutive samples.
Attach a small vector space (a *stalk*) to every vertex and edge: the filter's
state. Then connect the stalks with linear *restriction maps*. An assignment of
state vectors to vertices is a **global section** when neighbours agree on
every edge. With the right maps, the global sections are exactly the possible
input/output trajectories of a given filter. Filtering is then "extend a
section one edge at a time". Questions about filters become questions about
sheaves, which can be answered on any shape, not just a line.

## The maths

A cellular sheaf $`\mathcal{F}`$ on a graph assigns $`\mathcal{F}(v)=\mathbb{R}^{d_v}`$
to vertices, $`\mathcal{F}(e)=\mathbb{R}^{k_e}`$ to edges, and a linear map
$`\mathcal{F}_{v\trianglelefteq e}:\mathcal{F}(v)\to\mathcal{F}(e)`$ to each incidence. The
coboundary collects all agreement conditions:

```math
(\delta c)_e \;=\; \mathcal{F}_{h\trianglelefteq e}\,c_h \;-\; \mathcal{F}_{t\trianglelefteq e}\,c_t ,
\qquad e=(t\to h),
```

so that global sections are $`H^0=\ker\delta`$, and $`H^1=C^1/\mathrm{im}\,\delta`$
measures the obstructions to gluing.

For a state-space system $`x_{n+1}=Ax_n+Bu_n,\; y_n=Cx_n+Du_n`$, take vertex stalks
$`(x_n,u_n)\in\mathbb{R}^{N+1}`$ and edge stalks $`\mathbb{R}^{N}`$, with

```math
\mathcal{F}_{t\trianglelefteq e} = \begin{bmatrix}A & B\end{bmatrix},\qquad
\mathcal{F}_{h\trianglelefteq e} = \begin{bmatrix}I & 0\end{bmatrix},\qquad
i = (0,\dots,0,1),\qquad o = (C,\;D).
```

Agreement on edge $`e`$ says $`x_{n+1}=Ax_n+Bu_n`$: **global sections are
trajectories**. Essl's IIR construction (eqs. 16–18) is exactly this sheaf for
the direct-form-II (controllable canonical) realization. The test
`essl_corrected_is_the_direct_form_ii_state_space_sheaf` checks this matrix by
matrix.

## What this repository shows

### 1. The paper's output maps, as printed, compute a different filter

Eq. (19) gives the pole-zero output map as
$`o(x_0,\dots,x_{N-1},x)=b_0x+\sum_i b_i x_{N-i}`$. That is the FIR map (6)
unchanged. In direct form II the $`b_0`$ tap must multiply the *new internal
sample* $`w=x-\sum_j a_j x_{N-j}`$, not the raw input $`x`$. Likewise, the all-pole
map (14), $`x_{N-1}+x`$, should be $`w`$. As printed, neither reproduces the paper's
own difference equations (7) and (15) once there is feedback. The corrected map is

```math
o(x_0,\dots,x_{N-1},x) \;=\; b_0\Bigl(x-\sum_{j=1}^{N}a_jx_{N-j}\Bigr)+\sum_{i=1}^{N}b_ix_{N-i}.
```

The error of the printed version is exactly $`b_0\,(u-w)`$, where $`w=u/A(z)`$. A
property test checks this identity on hundreds of random filters. The
construction and the theorem (finite-dimensional stalks suffice) are unaffected.

```
$ cargo run --release --example paper_erratum
filter                                      corrected   as printed
FIR 0.5 + 0.3z^-1 + 0.2z^-2                  2.22e-16     2.22e-16
Butterworth LP, fc = 0.1                     6.66e-16      3.10e-1
resonator above                              5.66e-15       1.05e1
all-pole 1/(1-0.7z^-1-0.1z^-2), eq.14        8.88e-16       1.11e0
```

### 2. Every construction is verified against the difference equation

```
$ cargo run --release --example verify
2000 random stable filters, orders 1-8, inputs of 2-201 samples
worst error relative to (1 + max|y|):

  Essl sheaf (corrected o), streamed         2.3e-13
  DF-II state-space sheaf                    2.3e-13
  transposed DF-II sheaf                     2.6e-13
  random change of state basis               2.6e-10
  global solve [δ; i; pin] c = [0; u; 0]     1.6e-13
  Essl sheaf, o as printed                   3.0e0   <- the paper's eq. (19)
```

Two independent ways of computing a section agree:

- **Streaming**: extend the section edge by edge, solving
  $`[\mathcal{F}_{h\trianglelefteq e};\,i]\,c_{n+1}=[\mathcal{F}_{t\trianglelefteq e}c_n;\,u_{n+1}]`$.
  This is ordinary filtering, $`O(T)`$.
- **Global**: solve $`\delta c=0`$ with the input maps pinned, on the whole
  complex at once. Without an initial condition the solution space has
  dimension exactly $`N`$ (the free initial state), and $`\dim H^0=T+N`$. Both
  facts are tested.

### 3. Irregular and event-based sampling

Essl notes that a line complex carries no metric, so irregular sampling "fits".
This crate supplies the metric. A continuous-time system is discretised
**separately on every edge** with that edge's time step,
$`A_e=e^{A\Delta t_e}`$ and $`B_e=\int_0^{\Delta t_e}e^{As}\,ds\,B`$. Both come from one
matrix exponential, computed by Padé scaling-and-squaring:

```math
\exp\left(\begin{bmatrix}A & B\\ 0 & 0\end{bmatrix}\Delta t_e\right)
= \begin{bmatrix}A_e & B_e\\ 0 & I\end{bmatrix}.
```

The result is exact for held inputs at
any spacing.

![Butterworth low-pass on irregularly sampled data](figures/irregular.svg)

```
45 samples, gaps from 0.010 s to 0.450 s
max |sheaf (per-edge maps) - RK4| = 4.1e-12
max |uniform-rate shortcut - RK4| = 1.7e0
```

### 4. Loops: periodic steady state and resonance via cohomology

Glue the end of a line back to its start and you get the cycle $`C_P`$. A global
section there is a $`P`$-periodic trajectory, and with no first vertex there is
nothing to recurse from. Going once round the loop multiplies the state by the
monodromy $`A^P`$. The periodic response to a periodic input is **unique iff
$`I-A^P`$ is invertible**, i.e. iff no pole is a $`P`$-th root of unity. For any
maps, $`\dim H^0-\dim H^1=P`$ (Euler characteristic).

![Gain read off periodic sections vs the frequency response](figures/periodic.svg)

```
max | gain read off the periodic sections - |H(e^jw)| | = 1.9e-15
undamped oscillator with period 8:
  loop of length  8: unique response = false  free oscillations (nullity, zero input) = 2  drive at own frequency solvable = false
  loop of length  9: unique response = true   free oscillations (nullity, zero input) = 0  drive at own frequency solvable = true
```

This replaces ad hoc "gluing heuristics" (averaging states that arrive by
different paths) with the actual sheaf-theoretic answer: solve for the
sections, and read existence and uniqueness off the linear algebra.

### 5. Finding corrupted samples by inconsistency

If both the input and the output of a known filter are measured, clean data is
a global section. A glitch makes the record inconsistent. Fitting a section in
the $`\ell^1`$ sense (IRLS), then refitting by least squares without the flagged
samples, locates each fault in time and channel and measures its size. The
initial state is unknown throughout.

![Residuals isolate three injected faults](figures/fault.svg)

```
injected faults (sample, channel, size):      flagged by the sheaf fit:
    37  output +0.500                              37  output +0.500
    88  input  -1.200                              88  input  -1.202
   121  output -0.350                             121  output -0.350
```

### 6. It is a general filter type: real filtering jobs

Standard designs (Butterworth filters of any order, RBJ biquads, chains of
them) become state-space sheaves too. A chain is **one** sheaf: series
connection is a direct sum of the state stalks over the same line, glued by a
coupling block. The jobs below run through the same section-extension code as
everything else. The signals are synthetic, so the true answer is known.

![ECG cleaned by one sheaf](figures/ecg.svg)

```
$ cargo run --release --example real_world
ECG clean-up chain: 4 sections, one sheaf with stalk dimension 9
  max |one sheaf - sections in turn| = 1.2e-12
  rms error vs clean ECG: recorded 0.270 mV, cleaned 0.018 mV

Keypad tones, 8 band-pass sheaves:
  sent 0123456789   SNR   20 dB  decoded 0123456789   ok
  sent *#ABCD       SNR   10 dB  decoded *#ABCD       ok
  sent 8005550199   SNR    3 dB  decoded 8005550199   ok
  sent 911          SNR    0 dB  decoded 911          ok
```

- **ECG**: 0.5 Hz high-pass (baseline wander), a 50/60 Hz notch (mains hum)
  and a 40 Hz low-pass (muscle noise) in one 8th-order sheaf. It runs
  zero-phase: along the line, then along the line with its orientation
  reversed, so the heartbeats are not delayed.
- **DTMF**: eight RBJ band-pass sheaves decode phone keypad tones, correct down
  to 0 dB signal-to-noise.
- **Long recordings**: `stream_in_blocks` filters in blocks, carrying each
  block's last edge value into the next as its initial condition. Gluing these
  local sections reproduces the global one exactly.
- **Audio** (in the web demo): hum removal, telephone band, low-pass and
  high-pass, or your own z-plane design, on a built-in clip or your own file,
  with playback.

## Numerical notes

- Ranks, null spaces and least-squares solves use a **one-sided Jacobi SVD**
  (`src/linalg.rs`). The property tests found an 18×18 system where `nalgebra`
  0.35's SVD reconstructs the input with an error of about 1e-4. Exact-section
  solves need better than that. The failing matrix is kept as a regression test.
- The resonance test uses an absolute-scale criterion on
  $`\sigma_{\min}(I-A^P)`$, because at an exact resonance that matrix is pure
  rounding error and a relative rank test would be fooled.

## Layout

| module | contents |
|---|---|
| `complex` | oriented 1-dimensional simplicial complexes, Betti numbers |
| `sheaf` | cellular sheaves, coboundary, sheaf Laplacian, cohomology, consistency radius |
| `lti` | reference filters: difference equation, frequency response, poles |
| `realization` | DF-II, transposed DF-II, similarity transforms |
| `filter_sheaf` | Robinson FIR and Essl IIR sheaves, state-space sheaves, streaming and global solves |
| `irregular` | matrix exponential, per-edge ZOH discretisation, RK4 reference |
| `periodic` | cycle complexes, monodromy, periodic steady state |
| `fault` | ℓ¹ section fitting for fault localisation |
| `applications` | ECG clean-up, DTMF decoding, block streaming |
| `linalg` | one-sided Jacobi SVD |
| `web/` | WebAssembly bindings (`web/wasm`) and the interactive page |

## Running

```sh
cargo test --release                       # 24 unit tests + 4 property tests (1,200 random filters)
cargo run --release --example verify       # 2,000 random filters, all constructions
cargo run --release --example paper_erratum
cargo run --release --example irregular
cargo run --release --example periodic
cargo run --release --example fault
cargo run --release --example real_world   # each example writes its figure to figures/
```

## Roadmap

- Fixed-point (Q15/Q31) sheaves: coefficient quantisation and limit cycles seen as perturbed restriction maps.
- Trees and general graphs: filters that branch and merge (sensor networks), with $`H^1`$ as the obstruction to merging.
- `no_std` streaming core for microcontrollers.

## References

- G. Essl, "Topological IIR Filters Over Simplicial Topologies via Sheaves," *IEEE Signal Processing Letters* 27, 1215–1219, 2020. doi:10.1109/LSP.2020.3005548
- M. Robinson, *Topological Signal Processing*, Springer, 2014.
- J. Hansen and R. Ghrist, "Toward a spectral theory of cellular sheaves," *J. Appl. Comput. Topology* 3, 2019.
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., 2013 (Padé scaling and squaring; Jacobi SVD).
- C. F. Van Loan, "Computing integrals involving the matrix exponential," *IEEE Trans. Automatic Control* 23, 1978.

## License

MIT
