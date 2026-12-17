//! A minimal reader for PhysioNet WFDB records: the header (`.hea`),
//! format-212 signal files (`.dat`) and MIT-format annotations (`.atr`).
//! Enough for the MIT-BIH Arrhythmia and Noise Stress Test databases.

use crate::{Error, Result};
use std::path::Path;

/// One signal of a record, in physical units (mV for MIT-BIH).
#[derive(Debug, Clone)]
pub struct Signal {
    /// Description from the header, e.g. `MLII`.
    pub name: String,
    /// Samples in physical units.
    pub samples: Vec<f64>,
}

/// A record: its sampling rate and signals.
#[derive(Debug, Clone)]
pub struct Record {
    /// Sampling frequency in Hz.
    pub fs: f64,
    /// The signals, in header order.
    pub signals: Vec<Signal>,
}

/// One annotation: its sample index and MIT annotation code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Annotation {
    /// Sample index.
    pub sample: usize,
    /// MIT annotation code (1 = normal beat, 5 = PVC, …).
    pub code: u8,
    /// Auxiliary text, e.g. the rhythm `(VFL` on a rhythm-change annotation.
    pub aux: String,
}

impl Annotation {
    /// Whether the code is a beat in the sense of ANSI/AAMI EC57
    /// (N, L, R, B, A, a, J, S, V, r, F, e, j, n, E, /, f, Q, ?).
    pub fn is_beat(&self) -> bool {
        matches!(self.code, 1..=13 | 25 | 30 | 34 | 35 | 38 | 41)
    }
}

struct SignalSpec {
    format: u32,
    gain: f64,
    baseline: f64,
    name: String,
}

/// Parses a header: `(fs, n_samples, signal specs)`.
fn parse_header(text: &str) -> Result<(f64, usize, Vec<SignalSpec>)> {
    let bad = |m: &str| Error::Invalid(format!("WFDB header: {m}"));
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let rec: Vec<&str> = lines
        .next()
        .ok_or_else(|| bad("empty"))?
        .split_whitespace()
        .collect();
    let n_sig: usize = rec
        .get(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| bad("signal count"))?;
    let fs: f64 = rec
        .get(2)
        .and_then(|s| s.split('/').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or(250.0);
    let n: usize = rec
        .get(3)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| bad("length"))?;
    let mut specs = Vec::with_capacity(n_sig);
    for _ in 0..n_sig {
        let f: Vec<&str> = lines
            .next()
            .ok_or_else(|| bad("missing signal line"))?
            .split_whitespace()
            .collect();
        let format: u32 = f
            .get(1)
            .and_then(|s| s.split(['x', ':', '+']).next())
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| bad("format"))?;
        // gain field: "200", "200(1024)" or "200(1024)/mV"
        let gain_field = f.get(2).copied().unwrap_or("200");
        let gain_num = gain_field.split(['(', '/']).next().unwrap_or("200");
        let mut gain: f64 = gain_num.parse().map_err(|_| bad("gain"))?;
        if gain == 0.0 {
            gain = 200.0;
        }
        let adc_zero: f64 = f.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let baseline = gain_field
            .split_once('(')
            .and_then(|(_, r)| r.split(')').next())
            .and_then(|s| s.parse().ok())
            .unwrap_or(adc_zero);
        let name = if f.len() > 8 {
            f[8..].join(" ")
        } else {
            String::new()
        };
        specs.push(SignalSpec {
            format,
            gain,
            baseline,
            name,
        });
    }
    Ok((fs, n, specs))
}

/// Unpacks format 212: pairs of 12-bit two's-complement samples in 3 bytes.
fn unpack_212(bytes: &[u8], n_sig: usize, n: usize) -> Vec<Vec<i32>> {
    let mut out = vec![Vec::with_capacity(n); n_sig];
    let total = n * n_sig;
    let sext = |v: i32| if v & 0x800 != 0 { v - 0x1000 } else { v };
    let mut k = 0;
    for chunk in bytes.as_chunks::<3>().0 {
        let (b0, b1, b2) = (
            i32::from(chunk[0]),
            i32::from(chunk[1]),
            i32::from(chunk[2]),
        );
        for v in [b0 | ((b1 & 0x0F) << 8), b2 | ((b1 & 0xF0) << 4)] {
            if k < total {
                out[k % n_sig].push(sext(v));
                k += 1;
            }
        }
    }
    out
}

impl Record {
    /// Reads `<base>.hea` and its format-212 signal file.
    pub fn read(base: &Path) -> Result<Self> {
        let io = |e: std::io::Error| Error::Invalid(format!("{}: {e}", base.display()));
        let header = std::fs::read_to_string(base.with_extension("hea")).map_err(io)?;
        let (fs, n, specs) = parse_header(&header)?;
        if specs.iter().any(|s| s.format != 212) {
            return Err(Error::Invalid("only format 212 is supported".into()));
        }
        let bytes = std::fs::read(base.with_extension("dat")).map_err(io)?;
        Ok(Self::from_212(fs, n, &specs, &bytes))
    }

    /// Builds a record from raw format-212 bytes (`n` frames).
    fn from_212(fs: f64, n: usize, specs: &[SignalSpec], bytes: &[u8]) -> Self {
        let raw = unpack_212(bytes, specs.len(), n);
        let signals = specs
            .iter()
            .zip(raw)
            .map(|(s, r)| Signal {
                name: s.name.clone(),
                samples: r
                    .into_iter()
                    .map(|v| (f64::from(v) - s.baseline) / s.gain)
                    .collect(),
            })
            .collect();
        Self { fs, signals }
    }

    /// Parses a record held in memory (header text and `.dat` bytes).
    pub fn from_bytes(header: &str, dat: &[u8]) -> Result<Self> {
        let (fs, n, specs) = parse_header(header)?;
        if specs.iter().any(|s| s.format != 212) {
            return Err(Error::Invalid("only format 212 is supported".into()));
        }
        Ok(Self::from_212(fs, n, &specs, dat))
    }
}

/// Sample ranges `[start, end)` of ventricular flutter or fibrillation
/// (rhythm annotations `(VFL` / `(VF` up to the next rhythm change), which
/// ANSI/AAMI EC57 excludes from QRS-detection scoring.
pub fn flutter_episodes(ann: &[Annotation], n_samples: usize) -> Vec<(usize, usize)> {
    const RHYTHM: u8 = 28;
    let mut out = Vec::new();
    let mut open: Option<usize> = None;
    for a in ann.iter().filter(|a| a.code == RHYTHM) {
        let vf = a.aux.starts_with("(VF");
        match (open, vf) {
            (None, true) => open = Some(a.sample),
            (Some(s), false) => {
                out.push((s, a.sample));
                open = None;
            }
            _ => {}
        }
    }
    if let Some(s) = open {
        out.push((s, n_samples));
    }
    out
}

/// Reads MIT-format annotations (`<base>.atr`).
pub fn read_annotations(base: &Path) -> Result<Vec<Annotation>> {
    let bytes = std::fs::read(base.with_extension("atr"))
        .map_err(|e| Error::Invalid(format!("{}: {e}", base.display())))?;
    Ok(parse_annotations(&bytes))
}

/// Parses MIT-format annotation bytes: 16-bit little-endian words, the top
/// 6 bits a code and the low 10 bits the time since the previous annotation,
/// with escape codes for long intervals (SKIP) and auxiliary fields.
pub fn parse_annotations(bytes: &[u8]) -> Vec<Annotation> {
    const SKIP: u16 = 59;
    const NUM: u16 = 60;
    const SUB: u16 = 61;
    const CHN: u16 = 62;
    const AUX: u16 = 63;
    let word = |k: usize| -> Option<u16> {
        Some(u16::from_le_bytes([*bytes.get(k)?, *bytes.get(k + 1)?]))
    };
    let mut out: Vec<Annotation> = Vec::new();
    let mut t: i64 = 0;
    let mut k = 0;
    while let Some(w) = word(k) {
        k += 2;
        let (code, iv) = (w >> 10, w & 0x3FF);
        match code {
            0 if iv == 0 => break,
            SKIP => {
                // a 32-bit interval follows, high word first
                let (Some(hi), Some(lo)) = (word(k), word(k + 2)) else {
                    break;
                };
                k += 4;
                t += i64::from((u32::from(hi) << 16 | u32::from(lo)) as i32);
            }
            NUM | SUB | CHN => {}
            AUX => {
                let len = usize::from(iv);
                if let (Some(last), Some(text)) = (out.last_mut(), bytes.get(k..k + len)) {
                    let text: &[u8] = text;
                    last.aux = String::from_utf8_lossy(text)
                        .trim_end_matches('\0')
                        .to_owned();
                }
                k += len + len % 2;
            }
            _ => {
                t += i64::from(iv);
                out.push(Annotation {
                    sample: usize::try_from(t).unwrap_or(0),
                    code: code as u8,
                    aux: String::new(),
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_212_with_sign() {
        // samples 0x123 and 0xFFF (-1): b0 = 0x23, b1 = (0xF << 4) | 0x1, b2 = 0xFF
        let v = unpack_212(&[0x23, 0xF1, 0xFF], 2, 1);
        assert_eq!(v, vec![vec![0x123], vec![-1]]);
    }

    #[test]
    fn parses_header_and_annotations() {
        let h = "100 2 360 2\n100.dat 212 200 11 1024 995 -22131 0 MLII\n100.dat 212 200 11 1024 1011 20052 0 V5\n";
        let (fs, n, s) = parse_header(h).unwrap();
        assert_eq!(
            (fs, n, s.len(), s[0].baseline, s[1].name.as_str()),
            (360.0, 2, 2, 1024.0, "V5")
        );
        // N at t=18, aux of 3 bytes (padded), then V 300 samples later, then end
        let mut b = Vec::new();
        for w in [1u16 << 10 | 18, 63 << 10 | 3] {
            b.extend(w.to_le_bytes());
        }
        b.extend([b'(', b'N', 0, 0]);
        for w in [5u16 << 10 | 300, 0] {
            b.extend(w.to_le_bytes());
        }
        let a = parse_annotations(&b);
        let got: Vec<(usize, u8, &str)> = a
            .iter()
            .map(|a| (a.sample, a.code, a.aux.as_str()))
            .collect();
        assert_eq!(got, vec![(18, 1, "(N"), (318, 5, "")]);
    }
}
