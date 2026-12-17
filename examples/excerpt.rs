//! Cuts the small real-data excerpt committed in `data/excerpt/` (used by the
//! tests and the web demo) from the full PhysioNet downloads.
//!
//! `data/fetch.sh && cargo run --release --example excerpt`

use sheaf_filters::wfdb::{Record, read_annotations};
use std::io::Write;
use std::path::Path;

const START_S: f64 = 300.0;
const SECONDS: f64 = 30.0;

fn write_signal(path: &Path, x: &[f64]) {
    // 200 units per mV, as in the source databases
    let bytes: Vec<u8> = x
        .iter()
        .flat_map(|v| ((v * 200.0).round() as i16).to_le_bytes())
        .collect();
    std::fs::write(path, bytes).expect("write");
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let out = root.join("excerpt");
    std::fs::create_dir_all(&out).expect("mkdir");
    for (db, name) in [
        ("mitdb", "100"),
        ("mitdb", "119"),
        ("nstdb", "bw"),
        ("nstdb", "ma"),
        ("nstdb", "em"),
    ] {
        let base = root.join(db).join(name);
        let rec = Record::read(&base).expect("run data/fetch.sh first");
        let (a, n) = ((START_S * rec.fs) as usize, (SECONDS * rec.fs) as usize);
        write_signal(
            &out.join(format!("{name}.i16")),
            &rec.signals[0].samples[a..a + n],
        );
        if db == "mitdb" {
            let mut f = std::fs::File::create(out.join(format!("{name}.beats"))).expect("create");
            for ann in read_annotations(&base).expect("annotations") {
                if ann.is_beat() && (a..a + n).contains(&ann.sample) {
                    writeln!(f, "{} {}", ann.sample - a, ann.code).expect("write");
                }
            }
        }
    }
    println!("wrote {}", out.display());
}
