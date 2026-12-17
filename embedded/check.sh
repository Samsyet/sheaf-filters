#!/bin/sh
# Runs the firmware on an emulated Cortex-M3 (QEMU lm3s6965evb) and checks
# that it prints exactly what the host build of the same code prints.
# Needs qemu-system-arm and the thumbv7m-none-eabi Rust target.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cargo run -q --release --manifest-path "$root/Cargo.toml" -p sheaf-q31 --example excerpt_beats > "$tmp/host.txt"
(cd "$root/embedded/firmware" && timeout 120 cargo run -q --release) > "$tmp/device.txt"
if diff -u "$tmp/host.txt" "$tmp/device.txt"; then
    echo "firmware output matches the host bit for bit ($(grep -c 'beat at' "$tmp/device.txt") beats)"
else
    echo "firmware output differs from the host" >&2
    exit 1
fi
