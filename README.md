# sheaf-filters

[![CI](https://github.com/Samsyet/sheaf-filters/actions/workflows/ci.yml/badge.svg)](https://github.com/Samsyet/sheaf-filters/actions/workflows/ci.yml)

**Digital filters as cellular sheaves, in Rust.** This crate implements G. Essl's
*Topological IIR Filters Over Simplicial Topologies via Sheaves* (IEEE Signal
Processing Letters 27, 2020), checks it against classical DSP, corrects two of
its output maps, and extends it to irregular sampling, loops, fault detection
and everyday filtering jobs.

![Impulse response with the paper's printed output map vs the corrected one](figures/paper_erratum.svg)

**At a glance**

- A from-scratch library of cellular sheaves on graphs: coboundary, cohomology,
  sheaf Laplacian, consistency radius, global sections.
- Every IIR or FIR filter, in any state-space realization, as a sheaf whose
  global sections are exactly its input/output trajectories.
- **An erratum to the paper**: two printed output maps compute a different
  filter once there is feedback. Corrected and proved by property tests.
- Verified against the difference equation on 2,000 random filters (worst
  error 2.3e-13), plus 37 unit and property tests in CI.
- Four extensions the paper only gestures at: irregular sampling, periodic
  steady state and resonance on loops, corrupted-sample detection, and real
  jobs (ECG clean-up, phone keypad decoding, audio).
- An interactive WebAssembly demo with no JavaScript dependencies.

**Interactive demo:** `web/` is a single page that runs this library compiled
to WebAssembly. You drag poles and zeros and watch the sections, the loop
analysis, fault finding, irregular sampling and real-world filtering update live.
Run it with `web/build.sh && cd web && python3 -m http.server`, then open
<http://localhost:8000>.

**Contents:** [the idea](#the-idea-without-the-jargon) ·
[the maths](#the-maths) · [results](#what-this-repository-shows) ·
[engineering](#engineering) · [layout](#layout) · [running](#running)

## The idea, without the jargon

A digital filter keeps a small amount of memory, its *state*, and updates it
once per sample. Usually you write that as a loop. This project writes it as a
*shape* instead.

Put a dot (a **vertex**) at every sample time and join consecutive dots with a
line (an **edge**). At every vertex, keep a small list of numbers: the filter's
state at that time and the input sample. At every edge, write down a rule
that the numbers at its two ends must obey: "the state on the right is what the
filter makes from the state and input on the left". A choice of numbers at
every vertex that obeys every edge's rule is called a **global section**.

The global sections are exactly the possible recordings of the filter: every
valid input and output sequence, and nothing else. So instead of "run the
filter", you can ask questions about the shape:

- Does a consistent answer exist? How many are there? (Filtering, resonance.)
- If the samples are unevenly spaced, the rules simply differ from edge to edge.
  (Irregular sampling.)
- If the line is bent into a circle, an answer must come back to where it
  started. (Periodic signals, and when they are unique.)
- If a measured recording breaks a few rules, which rules? (Finding glitches.)

The mathematics that makes this precise, and that answers these questions for
any shape, is the theory of **cellular sheaves**.

## The maths

### Cellular sheaves on a graph

A cellular sheaf $`\mathcal{F}`$ on a graph assigns a vector space
$`\mathcal{F}(v)=\mathbb{R}^{d_v}`$ (a *stalk*) to every vertex, a stalk
$`\mathcal{F}(e)=\mathbb{R}^{k_e}`$ to every edge, and a linear *restriction
map* $`\mathcal{F}_{v\trianglelefteq e}:\mathcal{F}(v)\to\mathcal{F}(e)`$ to every
vertex-edge incidence. A *0-cochain* $`c`$ picks one vector $`c_v`$ in every
vertex stalk. Its *coboundary* $`\delta c`$ measures the disagreement on each
edge:

```math
(\delta c)_e \;=\; \mathcal{F}_{h\trianglelefteq e}\,c_h \;-\; \mathcal{F}_{t\trianglelefteq e}\,c_t ,
\qquad e=(t\to h).
```

Stacking the stalks gives $`C^0=\bigoplus_v\mathcal{F}(v)`$ and
$`C^1=\bigoplus_e\mathcal{F}(e)`$, and $`\delta:C^0\to C^1`$ is one sparse
matrix. Then

- $`H^0=\ker\delta`$ is the space of **global sections**: cochains that agree
  on every edge.
- $`H^1=C^1/\mathrm{im}\,\delta`$ measures the **obstructions**: edge data that
  no cochain can produce. Its dimension is the number of independent
  conditions a problem must satisfy before it has a solution.
- $`L=\delta^{\mathsf T}\delta`$ is the **sheaf Laplacian**; $`c^{\mathsf T}Lc=\|\delta c\|^2`$
  is the total disagreement, and its kernel is $`H^0`$.
- The **consistency radius** $`\max_e\|(\delta c)_e\|`$ says how far a measured
  cochain is from being a section.

By rank-nullity, $`\dim H^0-\dim H^1=\dim C^0-\dim C^1`$: the **Euler
characteristic** depends only on the stalk dimensions, never on the maps. This
one identity drives most of the counting below.

### Filters as sheaves

Take a filter in state-space form, with state $`x_n\in\mathbb{R}^N`$:

```math
x_{n+1}=Ax_n+Bu_n,\qquad y_n=Cx_n+Du_n .
```

On the line with vertices $`0,\dots,T-1`$, use vertex stalks
$`(x_n,u_n)\in\mathbb{R}^{N+1}`$, edge stalks $`\mathbb{R}^{N}`$, and

```math
\mathcal{F}_{t\trianglelefteq e} = \begin{bmatrix}A & B\end{bmatrix},\qquad
\mathcal{F}_{h\trianglelefteq e} = \begin{bmatrix}I & 0\end{bmatrix}.
```

Agreement on the edge $`n\to n+1`$ reads $`x_{n+1}=Ax_n+Bu_n`$, which is the
state update itself. So **the global sections are exactly the trajectories of
the filter**. Two more linear maps read the signals off a stalk: the input map
$`i(x,u)=u`$ and the output map $`o(x,u)=Cx+Du`$ (this is Robinson's
*topological filter*, a diagram $`S_i\leftarrow S\rightarrow S_o`$).

**A worked example.** The one-pole filter $`x_{n+1}=ax_n+u_n`$ on three samples
has $`C^0=\mathbb{R}^6`$ with coordinates $`(x_0,u_0,x_1,u_1,x_2,u_2)`$,
$`C^1=\mathbb{R}^2`$, and

```math
\delta=\begin{bmatrix}-a & -1 & 1 & 0 & 0 & 0\\ 0 & 0 & -a & -1 & 1 & 0\end{bmatrix}.
```

Its rank is 2, so $`\dim H^0=6-2=4`$: three free input samples plus one free
initial state. Pinning the three inputs leaves exactly one free parameter,
the initial condition. Fixing it too gives one section: the filter's output.

**The count in general.** On a line with $`T`$ samples,
$`\dim C^0=T(N+1)`$ and $`\dim C^1=(T-1)N`$. The head map $`[I\;0]`$ is onto,
so $`\delta`$ is onto and $`H^1=0`$: a line never obstructs anything, which is
why ordinary filtering always works. Hence $`\dim H^0=T(N+1)-(T-1)N=T+N`$:
the inputs plus the initial state. The library checks both facts numerically.

**Realizations are isomorphic sheaves.** A change of state basis
$`x=P\tilde x`$ gives $`(P^{-1}AP,\,P^{-1}B,\,CP,\,D)`$. The maps
$`\mathrm{diag}(P,1)`$ on vertex stalks and $`P`$ on edge stalks form a sheaf
isomorphism, so direct form II, transposed direct form II and any other
realization give the same sections up to a change of coordinates. The verify
run below tests a random basis change on every filter.

**Essl's construction is one of these.** Essl builds the IIR sheaf from a
vertex stalk holding the last $`N`$ internal samples and the new input. That is
precisely the state-space sheaf of direct form II (the controllable canonical
form). The test `essl_corrected_is_the_direct_form_ii_state_space_sheaf`
checks it matrix by matrix, once the output map is corrected (next section).

### Filtering is extending a section

Given a section up to vertex $`n`$ and the next input $`u_{n+1}`$, the next
stalk must satisfy the edge condition and the input map:

```math
\begin{bmatrix}\mathcal{F}_{h\trianglelefteq e}\\ i\end{bmatrix} c_{n+1}
=\begin{bmatrix}\mathcal{F}_{t\trianglelefteq e}\,c_n\\ u_{n+1}\end{bmatrix}.
```

That is one small square solve per sample, which is ordinary filtering in
$`O(T)`$. The library factorises the left-hand matrix once and reuses it while
the maps stay the same; for irregular sampling the maps change per edge. The
alternative is to solve $`\delta c=0`$ with all inputs pinned on the whole
complex at once. Both methods are implemented and agree to rounding error.

### Operations on filters are operations on sheaves

- **Series connection.** Feeding filter 1 into filter 2 gives one sheaf whose
  stalks are direct sums, coupled by one off-diagonal block:

  ```math
  A=\begin{bmatrix}A_1 & 0\\ B_2C_1 & A_2\end{bmatrix},\quad
  B=\begin{bmatrix}B_1\\ B_2D_1\end{bmatrix},\quad
  C=\begin{bmatrix}D_2C_1 & C_2\end{bmatrix},\quad D=D_2D_1 .
  ```

  A chain of second-order sections is therefore a single sheaf on a single
  line, not a pipeline of separate filters.
- **Zero-phase filtering** runs the sheaf along the line, then along the line
  with its orientation reversed. Phase shifts cancel and the magnitude is squared.
- **Block streaming is the gluing axiom.** Sections on two blocks that agree on
  their shared vertex glue to a section of the union. So a long recording can
  be filtered block by block, passing one stalk between blocks, with exactly
  the result of the whole line and memory bounded by the block size.

### Loops: periodic signals and resonance

Glue the last vertex of a line of $`P`$ samples back to the first, and you get
the cycle $`C_P`$. Now $`\dim C^0=P(N+1)`$ and $`\dim C^1=PN`$, so for any
filter

```math
\dim H^0-\dim H^1=P .
```

A section is a $`P`$-periodic trajectory. There is no first vertex to start
from; going once round the loop gives

```math
x_P = A^Px_0+\sum_{k=0}^{P-1}A^{P-1-k}Bu_k ,
```

and periodicity asks for $`x_P=x_0`$. With the inputs pinned, that is
$`(I-A^P)\,x_0=\sum_k A^{P-1-k}Bu_k`$. So the periodic response is **unique
exactly when $`I-A^P`$ is invertible**, that is, when no pole $`\lambda`$
satisfies $`\lambda^P=1`$. When a pole is a $`P`$-th root of unity, the filter
resonates with the loop: free oscillations appear (extra sections) and some
periodic inputs have no periodic response at all ($`H^1\neq0`$). The library
reads both dimensions off one $`N\times(N+P)`$ matrix: with
$`r=\mathrm{rank}\,[\,I-A^P\;\; A^{P-1}B\;\cdots\;B\,]`$,
$`\dim H^1=N-r`$ and $`\dim H^0=N+P-r`$, instead of a rank of the full
$`PN\times P(N+1)`$ coboundary. Driving the loop with a sampled cosine and
reading the amplitude off the section reproduces $`|H(e^{j\omega})|`$ to
1.9e-15.

### Irregular sampling

A line has no lengths, so uneven sample spacing has to live in the maps. For a
continuous-time filter $`\dot x=A_cx+B_cu`$ with the input held between
samples, the exact update over a gap $`\Delta t_e`$ is
$`A_e=e^{A_c\Delta t_e}`$, $`B_e=\int_0^{\Delta t_e}e^{A_cs}\,ds\,B_c`$.
Each edge gets its own pair, from one matrix exponential (Van Loan, 1978):

```math
\exp\left(\begin{bmatrix}A_c & B_c\\ 0 & 0\end{bmatrix}\Delta t_e\right)
= \begin{bmatrix}A_e & B_e\\ 0 & I\end{bmatrix}.
```

The sheaf is no longer constant along the line, but nothing else changes.

### Finding corrupted samples

If a known filter's input and output are both recorded, a clean recording is a
global section. A glitch on one sample breaks consistency around that sample
only. Write every section as $`c=Kz`$ for a basis $`K`$ of $`H^0`$ (the unknown
initial state is part of $`z`$). Then fit

```math
\min_z \;\bigl\|\,M Kz - m\,\bigr\|_1 ,
```

where $`m`$ holds the measured inputs and outputs and $`M`$ reads them off the
stalks. The $`\ell^1`$ norm, unlike least squares, tolerates a few large
errors, so the fit follows the clean samples and the glitches stand out in the
residual. It is solved by iteratively reweighted least squares. Finally the
flagged samples are dropped and the rest refitted by least squares, which
removes the $`\ell^1`$ shrinkage and gives each fault's size accurately.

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
This crate supplies the metric: a continuous-time Butterworth low-pass is
discretised **separately on every edge** with that edge's time step
([maths](#irregular-sampling)). The result is exact for held inputs at any
spacing; the usual shortcut of pretending the samples are evenly spaced is not.

![Butterworth low-pass on irregularly sampled data](figures/irregular.svg)

```
45 samples, gaps from 0.010 s to 0.450 s
max |sheaf (per-edge maps) - RK4| = 4.1e-12
max |uniform-rate shortcut - RK4| = 1.7e0
```

### 4. Loops: periodic steady state and resonance via cohomology

On the cycle $`C_P`$ a section is a $`P`$-periodic trajectory, unique iff no
pole is a $`P`$-th root of unity ([maths](#loops-periodic-signals-and-resonance)).
Below, the gains read off periodic sections match the frequency response, and
an undamped oscillator with period 8 resonates with a loop of 8 samples but
not with a loop of 9.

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

Three glitches are injected into a recorded input and output; the initial state
is unknown. A robust ($`\ell^1`$) section fit ([maths](#finding-corrupted-samples))
finds each one, says whether it hit the input or the output, and measures its
size.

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

## Engineering

```mermaid
flowchart LR
  complex[complex<br/>graphs, Betti numbers] --> sheaf[sheaf<br/>coboundary, cohomology]
  linalg[linalg<br/>Jacobi SVD] --> sheaf
  lti[lti<br/>designs, references] --> realization[realization<br/>state space, cascades]
  sheaf --> filter[filter_sheaf<br/>sections, solves]
  realization --> filter
  filter --> irregular & periodic & fault & applications
  filter --> wasm[web/wasm<br/>C ABI] --> page[web/index.html]
```

**Verification first.** Every construction is checked against an independent
reference, never against itself:

- the direct difference equation for every filter (2,000 random filters,
  orders 1–8, plus 1,200 more in property tests);
- a high-accuracy RK4 integration for irregular sampling;
- the analytic frequency response for loop gains;
- known injected faults for fault finding, and a known clean signal for the
  ECG demo.

The property tests (`proptest`) found the most important bug in the project:
`nalgebra`'s SVD losing four digits on one matrix (below).

**Numerical choices.**

- Ranks, null spaces and least-squares solves use a **one-sided Jacobi SVD**
  (`src/linalg.rs`). The property tests found an 18×18 system where `nalgebra`
  0.35's SVD reconstructs the input with an error of about 1e-4, which breaks
  exact-section solves. Jacobi SVD is slower but accurate to high relative
  precision. The failing matrix is kept as a regression test.
- The resonance test uses an absolute-scale criterion on
  $`\sigma_{\min}(I-A^P)`$, because at an exact resonance that matrix is pure
  rounding error and a relative rank test would be fooled.
- The matrix exponential uses Padé(8,8) with scaling and squaring.
- Fault finding builds the section basis by streaming, in $`O(T^2)`$ rather
  than through an SVD of the whole coboundary, and solves each reweighted step
  by Householder QR. That took it from 2.5 s to 0.11 s.

**Speed.** The sheaf form is built for analysis, not to beat a hand-written
filter loop. It is still far faster than real time:

```
$ cargo run --release --example throughput
1000000 samples, million samples per second (single core)

filter                        difference eq.   sheaf, blocks    max diff
Butterworth, order 2                   138.0             6.1     1.1e-15
Butterworth, order 4                    87.1             4.0     1.8e-15
Butterworth, order 8                    44.4             2.1     2.9e-15
```

That is 40–130 times faster than real time for 48 kHz audio.

**WebAssembly without a toolchain.** The demo's bindings (`web/wasm`) use a
plain C ABI over shared buffers, so the browser needs no `wasm-bindgen` glue:
one `fetch`, one `WebAssembly.instantiate`, about 300 KB. Plotting is an
optional feature, so the core library builds for `wasm32` with only
`nalgebra`.

**CI** runs `rustfmt`, `clippy -D warnings`, all tests, the 2,000-filter
verification and the WebAssembly build on every push.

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
cargo test --release                       # 33 unit tests + 4 property tests (1,200 random filters)
cargo run --release --example verify       # 2,000 random filters, all constructions
cargo run --release --example paper_erratum
cargo run --release --example irregular
cargo run --release --example periodic
cargo run --release --example fault
cargo run --release --example real_world   # each example writes its figure to figures/
cargo run --release --example throughput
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
