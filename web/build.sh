#!/bin/sh
# Builds the WebAssembly module and places it next to index.html.
set -e
cd "$(dirname "$0")/.."
cargo build --release -p sheaf-wasm --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/sheaf_wasm.wasm web/sheaf.wasm
ls -l web/sheaf.wasm
