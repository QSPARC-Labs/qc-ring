//! `square` against the naive product, and `square_n` against moving each
//! coefficient `i` to `i 2^n mod r`, for any `n`, with dirty padding and a
//! dirty output.

#![no_main]

use libfuzzer_sys::fuzz_target;
use qc_ring_fuzz::{Input, naive_mul, naive_square_n};

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let ring = input.ring();
    let a = input.element(&ring);
    let mut out = input.element(&ring);

    ring.square(&mut out, &a).expect("lengths are right");
    assert_eq!(out, naive_mul(&ring, &a, &a), "square, r = {}", ring.r());

    // Small n half the time, any n otherwise.
    let n = if input.byte() & 1 == 0 {
        usize::from(input.byte() % 65)
    } else {
        usize::try_from(input.u64()).unwrap_or(usize::MAX)
    };
    let mut out = input.element(&ring);
    ring.square_n(&mut out, &a, n).expect("lengths are right");
    assert_eq!(
        out,
        naive_square_n(&ring, &a, n),
        "square_n, r = {}, n = {n}",
        ring.r()
    );
});
