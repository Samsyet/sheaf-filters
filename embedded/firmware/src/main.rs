//! Firmware: the fixed-point sheaf heartbeat detector on real ECG.
//!
//! Streams 30 s of MIT-BIH records 100 and 119 (stored in flash) through
//! `sheaf_q31::Detector` one sample at a time, as an ADC interrupt would, and
//! prints every beat over semihosting. The host build prints the same lines
//! (`cargo run -p sheaf-q31 --example excerpt_beats`); CI checks that the two
//! agree exactly.
//!
//! `cargo run --release` in this directory (needs `qemu-system-arm`).

#![no_std]
#![no_main]

use cortex_m_rt::entry;
use cortex_m_semihosting::{debug, hprintln};
use panic_halt as _;
use sheaf_q31::Detector;

static RECORD_100: &[u8] = include_bytes!("../../../data/excerpt/100.i16");
static RECORD_119: &[u8] = include_bytes!("../../../data/excerpt/119.i16");

#[entry]
fn main() -> ! {
    hprintln!("sheaf-q31 on a Cortex-M3: integer-only heartbeat detection, 360 Hz");
    hprintln!(
        "multiply-accumulates per sample: {}",
        sheaf_q31::macs_per_sample()
    );
    for (name, data) in [("100", RECORD_100), ("119", RECORD_119)] {
        let mut det = Detector::new();
        let mut count = 0u32;
        for b in data.as_chunks::<2>().0 {
            det.push(i16::from_le_bytes([b[0], b[1]]), |r| {
                count += 1;
                hprintln!("record {} beat at sample {}", name, r);
            });
        }
        hprintln!("record {}: {} beats", name, count);
    }
    debug::exit(debug::EXIT_SUCCESS);
    loop {
        cortex_m::asm::wfi();
    }
}
