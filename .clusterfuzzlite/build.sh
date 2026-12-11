#!/bin/bash -eu
# Builds the cargo-fuzz targets in fuzz/ and copies them to $OUT.
cd "$SRC/qc-ring"
# Fails if fuzz/Cargo.lock is out of date (a version bump updates it, see
# RELEASING.md); cargo fuzz has no --locked.
cargo fetch --locked --manifest-path fuzz/Cargo.toml
cargo fuzz build -O --debug-assertions
for f in fuzz/fuzz_targets/*.rs; do
    cp "fuzz/target/x86_64-unknown-linux-gnu/release/$(basename "${f%.*}")" "$OUT/"
done
