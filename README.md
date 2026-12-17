# sheaf-filters

[![CI](https://github.com/Samsyet/sheaf-filters/actions/workflows/ci.yml/badge.svg)](https://github.com/Samsyet/sheaf-filters/actions/workflows/ci.yml)

**Digital filters as cellular sheaves, in Rust.** This crate implements G. Essl's
*Topological IIR Filters Over Simplicial Topologies via Sheaves* (IEEE Signal
Processing Letters 27, 2020), checks it against classical DSP, corrects two of
its output maps, and extends it to irregular sampling, loops, fault detection,
trees and sensor networks, real clinical ECG, and an integer-only
microcontroller build.

![Dragging a pole in the interactive demo: the stalks, the section and the impulse response update live](figures/demo.gif)

<!-- Live demo: https://samsyet.github.io/sheaf-filters/ (enable after the repository is public; see .github/workflows/pages.yml) -->

**At a glance**

- A from-scratch library of cellular sheaves on graphs: coboundary, cohomology,
  sheaf Laplacian, consistency radius, global sections.
- Every IIR or FIR filter, in any state-space realization, as a sheaf whose
  global sections are exactly its input/output trajectories.
- **An erratum to the paper**: two printed output maps compute a different
  filter once there is feedback. Corrected and proved by property tests.
- Verified against the difference equation on 2,000 random filters (worst
  error 2.3e-13), plus 53 unit, property and real-data tests in CI.
- **Real data**: a heartbeat detector built from sheaf filters scores
  sensitivity 99.72% and positive predictivity 99.91% on all 48 records
  (109,494 beats) of the MIT-BIH Arrhythmia Database, and keeps working under
  real electrode-motion noise down to 6 dB.
- **Trees and sensor networks**: filtering on a branching history, and
  multi-sensor tracking as a sheaf on sensors × time. Its least-squares
  section equals the Kalman (Rauch–Tung–Striebel) smoother to 1e-11; the
  sheaf decides observability and finds a biased sensor.
- **On a microcontroller**: the same detector in 32-bit fixed point,
  `no_std`, no heap, no floats, running on an emulated Cortex-M3 in CI and
  matching the host bit for bit. Over the whole database it scores 99.73% /
  99.88%, as well as the floating-point version.
- More extensions the paper only gestures at: irregular sampling, periodic
  steady state and resonance on loops, corrupted-sample detection, everyday
  jobs (phone keypad decoding, audio).
- An interactive WebAssembly demo with no JavaScript dependencies.

**Interactive demo:** `web/` is a single page that runs this library compiled
to WebAssembly. You drag poles and zeros and watch the sections, the loop
analysis, fault finding, irregular sampling and real-world filtering update live.
Its real-ECG panel runs the detector on MIT-BIH recordings with real noise at
a level you choose. Run it with `web/build.sh && cd web && python3 -m
http.server`, then open <http://localhost:8000>.

**Contents:** [the idea](#the-idea-without-the-jargon) ·
[the maths](#the-maths) · [results](#what-this-repository-shows) ·
[real ECG](#7-real-data-the-mit-bih-arrhythmia-database) ·
[networks](#8-trees-and-sensor-networks) ·
[microcontroller](#9-on-a-microcontroller-fixed-point-no_std-cortex-m3) ·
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
$`O(T)`$. Solving it once and for all gives the edge's **extension operator**

```math
c_{n+1}=P\,c_n+g\,u_{n+1},\qquad
\begin{bmatrix}P & g\end{bmatrix}=
\begin{bmatrix}\mathcal{F}_{h\trianglelefteq e}\\ i\end{bmatrix}^{-1}
\begin{bmatrix}\mathcal{F}_{t\trianglelefteq e} & 0\\ 0 & 1\end{bmatrix},
```

which the library computes once per distinct set of restriction maps and
stores sparse. Edges with the same maps share them, so a test for "same maps"
is a pointer comparison. For irregular sampling the maps change per edge. The
alternative is to solve $`\delta c=0`$ with all inputs pinned on the whole
complex at once. Both methods are implemented and agree to rounding error.

**Trees.** Nothing above needs the complex to be a line: on a tree, extend
outwards from a root, edge by edge in breadth-first order. A tree has no
cycles, so the head maps being onto again gives $`H^1=0`$ and
$`\dim H^0=V+N`$: one free input per vertex plus the root's state. A
branching history (one past, several possible futures, each with its own
inputs) is a single global section (`run_on_tree`).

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

### Sensor networks: a sheaf on sensors × time

Several sensors watch one moving object with state
$`x_{n+1}=Ax_n+w_n`$, and sensor $`s`$ reads $`y_{s,n}=c_sx_n+v_{s,n}`$.

**The centralised sheaf** lives on the time line with stalks
$`x_n\in\mathbb{R}^N`$, tail map $`A`$ and head map $`I`$, so the coboundary on
edge $`n\to n+1`$ is the process noise $`x_{n+1}-Ax_n`$. Weighting edges by
$`Q^{-1}`$ and adding each reading as a weighted pin, the best-fitting
0-cochain minimises

```math
\|x_0-\mu_0\|^2_{P_0^{-1}}
+\sum_n\|x_{n+1}-Ax_n\|^2_{Q^{-1}}
+\sum_{s,n}\frac{(y_{s,n}-c_sx_n)^2}{\sigma_s^2},
```

a weighted sheaf Laplacian plus pins. That is exactly the Kalman smoother's
objective, so the least-squares section **is** the Rauch–Tung–Striebel
smoothed track (checked to 1e-11 against an independent RTS implementation).

**Observability is a sheaf question.** A state direction the sensors cannot
see is a global section of the noise-free sheaf that every measurement map
sends to zero. Counting those sections gives the same answer as the classical
rank test of the observability matrix, for every subset of sensors tried.

**The distributed sheaf** gives every sensor its own copy of the track: the
complex is the product of the time line with the sensors' communication graph.
Time edges carry $`A`$ (weight $`Q^{-1}/G`$ for $`G`$ sensors), and a link
between two sensors at the same time carries identity maps with weight
$`\lambda`$. Every square commutes ($`AI=IA`$), so this is a *local system*
with trivial monodromy, isomorphic to the constant sheaf $`\mathbb{R}^N`$, and

```math
H^k \;\cong\; \mathbb{R}^N\otimes H^k(\text{graph}),\qquad
\dim H^0=N,\quad \dim H^1=N\beta_1 .
```

$`H^1`$ measures how far local tracks can disagree around the cycles of the
network. As $`\lambda\to\infty`$ the copies are forced to agree and the
distributed section converges to the centralised one.

**Solving.** The normal equations are sparse and block tridiagonal along each
copy's time line. They are solved by conjugate gradients preconditioned with
an exact block-tridiagonal (Thomas) solve per copy. For the centralised
problem that preconditioner is the exact inverse, and **selected inversion**
of the same factorisation gives every posterior covariance $`P_n`$ without
forming the inverse.

**Finding a faulty sensor.** For each sensor, re-estimate the track without
it and predict its readings. The standardised miss

```math
z_{s,n}=\frac{y_{s,n}-c_s\hat x_n^{(-s)}}{\sqrt{c_sP_n^{(-s)}c_s^{\mathsf T}+\sigma_s^2}}
```

is about one in size for a healthy sensor. A sensor is flagged when it has the
largest score above 4.5 in at least 3 of 5 consecutive steps; it is removed
and the test repeated on the rest, so one bad sensor cannot hide another.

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
everything else. The signals in this example are synthetic, so the true
answer is known; section 7 runs the same chain on real recordings.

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

### 7. Real data: the MIT-BIH Arrhythmia Database

The standard benchmark for heartbeat detection: 48 half-hour two-lead
recordings at 360 Hz, every beat labelled by cardiologists (109,494 beats).
`src/wfdb.rs` reads PhysioNet's binary formats directly (12-bit packed
signals, annotation streams); `data/fetch.sh` downloads the databases.

The detector follows Pan and Tompkins (1985), with every filter a sheaf: a
5–15 Hz band-pass (two Butterworth sections in one sheaf, run zero-phase), a
five-point derivative sheaf, squaring, and a 150 ms moving-average sheaf,
then adaptive signal and noise thresholds, search-back for missed beats and
T-wave rejection. It is scored as the ANSI/AAMI EC57 standard prescribes: a
detection within 150 ms of a labelled beat is a hit, and ventricular flutter
episodes are not scored.

```
$ data/fetch.sh && cargo run --release --example mitdb
record   beats      TP    FN    FP   Se (%)  +P (%)
100       2273    2273     0     0   100.00  100.00
101       1865    1864     1     4    99.95   99.79
...
203       2980    2915    65    16    97.82   99.45
...
total   109494  109185   309    97    99.72   99.91

48 records, 24.1 hours of ECG processed in 11.5 s
```

Sensitivity 99.72% and positive predictivity 99.91% are in line with
published results for this algorithm on this database (Pan and Tompkins
reported 99.3% of beats detected). Record 203, with multiform ventricular
beats and heavy noise, is the hardest, as it is for other detectors.

**Under real noise.** The MIT-BIH Noise Stress Test Database supplies
recorded electrode-motion, muscle and baseline-wander noise. Added at a
chosen signal-to-noise ratio (by the database's own definition):

```
$ cargo run --release --features plot --example noise_stress
record   SNR (dB)   beats     FN     FP   Se (%)  +P (%)
118            12    2278      0      0   100.00  100.00
118             6    2278      2     52    99.91   97.77
118             0    2278     44    646    98.07   77.57
119            12    1987      0      1   100.00   99.95
119             6    1987      0     78   100.00   96.22
119             0    1987     27    917    98.64   68.13
```

![Real ECG with real noise at 6 dB, cleaned by one sheaf, with detected and labelled beats](figures/real_ecg.svg)

Thirty-second excerpts (records 100 and 119 and the three noises) are
committed in `data/excerpt/` so the tests and the web demo need no download.
The data are © PhysioNet, ODC-By 1.0; see `data/README.md`.

### 8. Trees and sensor networks

A tracking problem with five sensors on a ring: three position sensors along
different directions, one Doppler speed sensor, one more position sensor.
From step 180 the diagonal sensor reads 3 m too high.

```
$ cargo run --release --features plot --example network
Observability: unobservable directions of the state (0 = can track)
sensors                             sections  classical
east position                              2          2
east speed (Doppler)                       3          3
east position + north position             0          0

Cohomology of the network sheaf over 6 time steps: dim H⁰ = 4, dim H¹ = 104 (= N·β₁ = 4·26)

Against the Kalman/Rauch–Tung–Striebel smoother (300 steps, no fault):
  centralised sheaf section (one copy, one line)   max difference 1.0e-11
  distributed: each sensor's own copy, links of weight λ
    λ =      1: max difference 4.9e-1, 45 conjugate-gradient iterations
    λ =    100: max difference 4.1e-2, 378 conjugate-gradient iterations
    λ =   1000: max difference 4.6e-3, 1073 conjugate-gradient iterations

Fault: sensor 'diagonal position' reads 3 m too high from step 180
  declared faulty: 'diagonal position' from step 181 (95 readings flagged)
  position error after the fault: trusting every sensor 1.410 m, after removing the flagged one 0.127 m
```

![Track, leave-one-out scores per sensor, and the effect of removing the faulty sensor](figures/network.svg)

The fault is found one step after it starts and attributed to the right
sensor; this holds over 10 of 10 random seeds. Removing it brings the error
back from 1.4 m to 0.13 m.

### 9. On a microcontroller: fixed point, `no_std`, Cortex-M3

`embedded/sheaf-q31` is the heartbeat detector for a microcontroller. Its
build script uses this library, in `f64`, to compute each filter sheaf's
extension operator $`[P\,|\,g]`$ and output map, and stores them as Q3.28
constants with $`P`$ sparse. The device then extends the section one edge per
sample with 32-bit integers and 64-bit accumulators: 133 multiply-accumulates
per sample for the three sheaves, no heap, no floating point, no `unsafe`.
The detector logic is rewritten to be causal and integer-only, confirming
each beat about 0.2–0.4 s after it happens.

```
$ cargo run --release -p sheaf-q31 --example mitdb_q31
integer-only streaming detector, 48 records (EC57, flutter in 207 not scored)
  beats 109494, missed 294, false 131: Se 99.73 %, +P 99.88 %
```

The fixed-point, causal version is as accurate as the floating-point,
zero-phase one. `embedded/firmware` runs it on real ECG stored in flash on
QEMU's emulation of a TI LM3S6965 (Cortex-M3, 256 KB flash, 64 KB RAM). The
firmware takes 55 KB of flash, 43 KB of it the ECG itself; the detector's
whole state is about 3.5 KB of RAM. `embedded/check.sh`, run in CI, compares every line the emulated chip
prints with the host build: they match bit for bit.

## Engineering

```mermaid
flowchart LR
  complex[complex<br/>graphs, Betti numbers] --> sheaf[sheaf<br/>coboundary, cohomology]
  linalg[linalg<br/>Jacobi SVD] --> sheaf
  lti[lti<br/>designs, references] --> realization[realization<br/>state space, cascades]
  sheaf --> filter[filter_sheaf<br/>sections, solves]
  realization --> filter
  filter --> irregular & periodic & fault & applications
  sparse[sparse<br/>CSR, PCG, selected inverse] --> network[network<br/>sensors × time]
  sheaf --> network
  wfdb[wfdb<br/>PhysioNet formats] --> qrs[qrs<br/>beat detection]
  applications --> qrs
  filter --> q31[embedded/sheaf-q31<br/>Q3.28, no_std] --> fw[embedded/firmware<br/>Cortex-M3]
  filter --> wasm[web/wasm<br/>C ABI] --> page[web/index.html]
```

**Verification first.** Every construction is checked against an independent
reference, never against itself:

- the direct difference equation for every filter (2,000 random filters,
  orders 1–8, plus 1,200 more in property tests);
- a high-accuracy RK4 integration for irregular sampling;
- the analytic frequency response for loop gains;
- known injected faults for fault finding, and a known clean signal for the
  synthetic ECG demo;
- cardiologists' labels for real ECG, scored by the EC57 rules;
- an independent Rauch–Tung–Striebel smoother and the classical
  observability rank test for the network sheaf;
- the host build of the fixed-point code for the emulated microcontroller.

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
filter loop, but precomputing each edge's extension operator (sparse, shared
between edges with the same maps) keeps it within 3–5 times of one:

```
$ cargo run --release --example throughput
1000000 samples, million samples per second (single core)

filter                        difference eq.   sheaf, blocks    max diff
Butterworth, order 2                   141.0            27.7     1.1e-15
Butterworth, order 4                   106.4            22.5     1.8e-15
Butterworth, order 8                    52.2            16.4     3.1e-15
```

That is 340–580 times faster than real time for 48 kHz audio; the whole
MIT-BIH database (24 hours) takes 11.5 s, or about 7 s for the integer
version.

**WebAssembly without a toolchain.** The demo's bindings (`web/wasm`) use a
plain C ABI over shared buffers, so the browser needs no `wasm-bindgen` glue:
one `fetch`, one `WebAssembly.instantiate`, about 300 KB. Plotting is an
optional feature, so the core library builds for `wasm32` with only
`nalgebra`.

**CI** runs `rustfmt`, `clippy -D warnings`, all tests, the 2,000-filter
verification and the WebAssembly build on every push, and builds the
firmware and runs it in QEMU against the host's output.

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
| `wfdb` | PhysioNet WFDB reader: format-212 signals, annotations |
| `qrs` | Pan–Tompkins heartbeat detection with sheaf filters, EC57 scoring |
| `network` | sensor networks as sheaves on sensors × time, smoothing, observability, fault isolation |
| `sparse` | CSR matrices, preconditioned conjugate gradients, block-tridiagonal selected inversion |
| `linalg` | one-sided Jacobi SVD |
| `embedded/sheaf-q31` | `no_std` fixed-point extension operators and a streaming integer detector |
| `embedded/firmware` | Cortex-M3 firmware for QEMU's `lm3s6965evb`; `embedded/check.sh` |
| `data/` | download script, attribution, committed 30 s excerpts |
| `web/` | WebAssembly bindings (`web/wasm`) and the interactive page |

## Running

```sh
cargo test --workspace --release           # 53 tests: unit, property (1,200 random filters), real data
cargo run --release --example verify       # 2,000 random filters, all constructions
cargo run --release --example paper_erratum
cargo run --release --example irregular
cargo run --release --example periodic
cargo run --release --example fault
cargo run --release --example real_world   # the plotting examples write their figure to figures/
cargo run --release --example network
cargo run --release --example throughput

data/fetch.sh                              # MIT-BIH databases from PhysioNet (about 110 MB)
cargo run --release --example mitdb        # all 48 records
cargo run --release --example noise_stress
cargo run --release -p sheaf-q31 --example mitdb_q31

rustup target add thumbv7m-none-eabi       # and install qemu-system-arm
embedded/check.sh                          # firmware in QEMU vs host, bit for bit
```

## Roadmap

- Coefficient quantisation and limit cycles seen as perturbed restriction maps, with the consistency radius as the error bound.
- Merging branches (graphs with cycles in time): $`H^1`$ as the obstruction to reconciling two histories.
- A distributed solver that runs message passing on the sensors themselves instead of a central CG.

## References

- G. Essl, "Topological IIR Filters Over Simplicial Topologies via Sheaves," *IEEE Signal Processing Letters* 27, 1215–1219, 2020. doi:10.1109/LSP.2020.3005548
- M. Robinson, *Topological Signal Processing*, Springer, 2014.
- J. Hansen and R. Ghrist, "Toward a spectral theory of cellular sheaves," *J. Appl. Comput. Topology* 3, 2019.
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., 2013 (Padé scaling and squaring; Jacobi SVD).
- C. F. Van Loan, "Computing integrals involving the matrix exponential," *IEEE Trans. Automatic Control* 23, 1978.
- J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," *IEEE Trans. Biomedical Engineering* 32, 230–236, 1985.
- G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," *IEEE Eng. Med. Biol.* 20, 45–50, 2001.
- G. B. Moody, W. E. Muldrow and R. G. Mark, "A noise stress test for arrhythmia detectors," *Computers in Cardiology* 11, 381–384, 1984.
- A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation* 101, e215–e220, 2000.
- H. E. Rauch, F. Tung and C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems," *AIAA Journal* 3, 1445–1450, 1965.
- ANSI/AAMI EC57, *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms*.

## License

Code: MIT. ECG data in `data/excerpt/` and the web demo: PhysioNet, ODC-By 1.0 (see `data/README.md`).
