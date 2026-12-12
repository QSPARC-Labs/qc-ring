//! Rough timing of `Ring::mul`, `Ring::mul_vartime`, `Ring::invert` and
//! `Ring::square_n`; not a rigorous benchmark.
//!
//! Run with
//! `cargo run --release --example bench [vartime | invert | square_n] [r ...]`.
//! With no lengths it times `mul` or `mul_vartime` at the HQC ring lengths,
//! or `invert` or `square_n` (with `n = r / 2`) at the BIKE ring lengths.
//! Prints the median of 201 runs, after 20 untimed ones, and the scratch
//! size in bytes. Timings are comparable only between runs on the same
//! machine.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "picks the median of public timings"
)]

use qc_ring::Ring;
use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let invert = args.first().is_some_and(|a| a == "invert");
    let square_n = args.first().is_some_and(|a| a == "square_n");
    let vartime = args.first().is_some_and(|a| a == "vartime");
    if invert || square_n || vartime {
        args.remove(0);
    }
    let lengths: Vec<usize> = args
        .iter()
        .map(|a| a.parse().expect("r must be a positive integer"))
        .collect();
    let rs = if !lengths.is_empty() {
        lengths
    } else if invert || square_n {
        vec![12323, 24659, 40973]
    } else {
        vec![17669, 35851, 57637]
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
        let scratch_words = if invert {
            ring.invert_scratch_words()
        } else if square_n {
            0
        } else {
            ring.scratch_words()
        };
        let mut scratch = vec![0u64; scratch_words];

        let (warm_up, runs) = (20, 201);
        let mut times = Vec::with_capacity(runs);
        for i in 0..warm_up + runs {
            let start = Instant::now();
            if invert {
                let invertible = ring.invert(&mut out, &a, &mut scratch);
                core::hint::black_box(invertible.expect("lengths match"));
            } else if square_n {
                ring.square_n(&mut out, &a, r / 2).expect("lengths match");
            } else if vartime {
                ring.mul_vartime(&mut out, &a, &b, &mut scratch)
                    .expect("lengths match");
            } else {
                ring.mul(&mut out, &a, &b, &mut scratch)
                    .expect("lengths match");
            }
            let elapsed = start.elapsed();
            core::hint::black_box(&out);
            if i >= warm_up {
                times.push(elapsed);
            }
        }
        times.sort();
        println!(
            "r = {r:>6}  words = {w:>4}  scratch = {:>6} bytes  median = {:?}",
            scratch_words * 8,
            times[runs / 2]
        );
    }
}
