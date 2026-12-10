//! Entry points for cargo-checkct. BINSEC runs each `#[checkct]` function on
//! every target in `.cargo/config.toml`, with the values from `PrivateRng`
//! secret, and reports any branch, memory address, or multiply or divide
//! operand that depends on them. Every element input is secret; the
//! exponent of `square_n` is public. Run through `ct/check-checkct.sh`.

use crate::rng::PrivateRng;
use checkct_macros::checkct;
use core::hint::black_box;
use qc_ring::{Error, Ring};

/// `r = 83` is small enough for BINSEC to finish in well under a second,
/// and is supported by `invert`: it is prime and 2 generates the group mod
/// 83. Its two words go straight to the base case, so the Karatsuba
/// recursion is checked at `r = 17669` (HQC-128), whose 277 words take
/// seven levels with uneven halves (four on x86-64, where the base case is
/// the carry-less multiply on up to 20 words).
const RING: Ring = new_ring(83);
const W: usize = RING.words();
const RING_HQC: Ring = new_ring(17669);
const W_HQC: usize = RING_HQC.words();

const fn new_ring(r: usize) -> Ring {
    match Ring::new(r) {
        Ok(ring) => ring,
        Err(_) => panic!("invalid r"),
    }
}

/// No entry point needs a public random value, but the BINSEC script that
/// cargo-checkct writes replaces `__checkct_public_rand` and stops if the
/// linker has removed it.
#[used]
static KEEP_PUBLIC_RAND: fn() -> u8 = crate::rng::__checkct_public_rand;

/// The ring, hidden from the optimizer, so that the library code is
/// checked as compiled for any `r` rather than specialized to this one.
fn ring() -> Ring {
    black_box(RING)
}

fn secret<const N: usize>() -> [u64; N] {
    let mut rng = PrivateRng::new();
    core::array::from_fn(|_| rng.next_u64())
}

/// Ends the path on an error. Errors depend only on buffer lengths and `r`.
fn ok<T>(result: Result<T, Error>) -> T {
    match result {
        Ok(value) => value,
        Err(_) => panic!(),
    }
}

#[checkct]
pub fn mul() {
    let (a, b) = (secret::<W>(), secret::<W>());
    let mut out = [0; W];
    let mut scratch = [0; RING.scratch_words()];
    ok(ring().mul(&mut out, &a, &b, &mut scratch));
    black_box(out);
}

#[checkct]
pub fn mul_hqc() {
    let (a, b) = (secret::<W_HQC>(), secret::<W_HQC>());
    let mut out = [0; W_HQC];
    let mut scratch = [0; RING_HQC.scratch_words()];
    ok(black_box(RING_HQC).mul(&mut out, &a, &b, &mut scratch));
    black_box(out);
}

#[checkct]
pub fn mul_acc() {
    let (a, b, mut out) = (secret::<W>(), secret::<W>(), secret::<W>());
    let mut scratch = [0; RING.scratch_words()];
    ok(ring().mul_acc(&mut out, &a, &b, &mut scratch));
    black_box(out);
}

#[checkct]
pub fn square() {
    let a = secret::<W>();
    let mut out = [0; W];
    ok(ring().square(&mut out, &a));
    black_box(out);
}

#[checkct]
pub fn square_n() {
    let a = secret::<W>();
    let mut out = [0; W];
    ok(ring().square_n(&mut out, &a, black_box(77)));
    black_box(out);
}

/// The returned flag depends on `a` by design. It is only passed to
/// `black_box`, so the harness itself never branches on it.
#[checkct]
pub fn invert() {
    let a = secret::<W>();
    let mut out = [0; W];
    let mut scratch = [0; RING.invert_scratch_words()];
    let invertible = ok(ring().invert(&mut out, &a, &mut scratch));
    black_box((out, invertible));
}

/// Positive control, which must be reported: `square_n` with a secret
/// exponent. The exponent must be public: computing `2^n mod r` branches on
/// its bits.
#[checkct]
pub fn control_secret_exponent() {
    let a = secret::<W>();
    let n = PrivateRng::new().next_u32() as usize;
    let mut out = [0; W];
    ok(ring().square_n(&mut out, &a, n));
    black_box(out);
}
