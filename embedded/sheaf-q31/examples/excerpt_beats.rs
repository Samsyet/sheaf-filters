//! Prints exactly what the firmware prints, computed on the host, so the two
//! can be compared line by line.
//!
//! `cargo run -q --release -p sheaf-q31 --example excerpt_beats`

use sheaf_q31::Detector;

fn main() {
    println!("sheaf-q31 on a Cortex-M3: integer-only heartbeat detection, 360 Hz");
    println!(
        "multiply-accumulates per sample: {}",
        sheaf_q31::macs_per_sample()
    );
    for (name, data) in [
        ("100", &include_bytes!("../../../data/excerpt/100.i16")[..]),
        ("119", &include_bytes!("../../../data/excerpt/119.i16")[..]),
    ] {
        let mut det = Detector::new();
        let mut count = 0u32;
        for b in data.as_chunks::<2>().0 {
            det.push(i16::from_le_bytes([b[0], b[1]]), |r| {
                count += 1;
                println!("record {name} beat at sample {r}");
            });
        }
        println!("record {name}: {count} beats");
    }
}
