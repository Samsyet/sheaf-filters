# Data

The real-data examples use two PhysioNet databases. Both are published under
the [Open Data Commons Attribution License v1.0](https://physionet.org/content/mitdb/view-license/1.0.0/).

- **MIT-BIH Arrhythmia Database** (`mitdb/`): 48 half-hour two-lead ECG
  recordings at 360 Hz with beat-by-beat reference annotations.
  G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database,"
  *IEEE Engineering in Medicine and Biology* 20(3), 45–50, 2001.
  <https://physionet.org/content/mitdb/1.0.0/>
- **MIT-BIH Noise Stress Test Database** (`nstdb/`): real recordings of
  baseline wander (`bw`), muscle artefact (`ma`) and electrode motion (`em`).
  G. B. Moody, W. E. Muldrow and R. G. Mark, "A noise stress test for
  arrhythmia detectors," *Computers in Cardiology* 11, 381–384, 1984.
  <https://physionet.org/content/nstdb/1.0.0/>
- PhysioNet: A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and
  PhysioNet," *Circulation* 101(23), e215–e220, 2000.

`fetch.sh` downloads both (about 100 MB; not committed).

`excerpt/` is committed: 30 s (from 5:00) of lead 0 of records 100 and 119
and of each noise record, as little-endian `i16` at 200 units per mV, with the
beat annotations of that window (`sample code`, code 1 = normal, 5 =
premature ventricular). It is cut from the full data by
`cargo run --release --example excerpt`, and used by the tests and the web
demo.
