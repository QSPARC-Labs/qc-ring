//! Rough timing of `Ring::mul`; not a rigorous benchmark.
//!
//! Run with `cargo run --release --example bench [r ...]`. With no arguments
//! it times the HQC ring lengths. Prints the median of 51 runs and the
//! scratch size in bytes. Timings are comparable only between runs on the
//! same machine.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "picks the median of public timings"
)]

use qc_ring::Ring;
use std::time::Instant;

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("r must be a positive integer"))
        .collect();
    let rs = if args.is_empty() {
        vec![17669, 35851, 57637]
    } else {
        args
    };

    for r in rs {
        let ring = Ring::new(r).expect("valid r");
        let w = ring.words();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let a: Vec<u64> = (0..w).map(|_| next()).collect();
        let b: Vec<u64> = (0..w).map(|_| next()).collect();
        let mut out = vec![0u64; w];
        let mut scratch = vec![0u64; ring.scratch_words()];

        let runs = 51;
        let mut times = Vec::with_capacity(runs);
        for _ in 0..runs {
            let start = Instant::now();
            ring.mul(&mut out, &a, &b, &mut scratch)
                .expect("lengths match");
            times.push(start.elapsed());
            core::hint::black_box(&out);
        }
        times.sort();
        println!(
            "r = {r:>6}  words = {w:>4}  scratch = {:>6} bytes  median = {:?}",
            ring.scratch_words() * 8,
            times[runs / 2]
        );
    }
}
