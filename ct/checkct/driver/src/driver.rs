//! Entry points for cargo-checkct. BINSEC runs each `#[checkct]` function on
//! every target in `.cargo/config.toml`, with the values from `PrivateRng`
//! secret, and reports any branch, memory address, or multiply or divide
//! operand that depends on them. Every element input is secret, except the
//! right operand of `mul_vartime` and `mul_acc_vartime`, which comes from
//! `PublicRng`: public, but unknown to the analysis, so the result holds
//! for every value of it. The exponent of `square_n` is public. Run through
//! `ct/check-checkct.sh`.

use crate::rng::{PrivateRng, PublicRng};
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

/// The ring, hidden from the optimizer, so that the library code is
/// checked as compiled for any `r` rather than specialized to this one.
fn ring() -> Ring {
    black_box(RING)
}

fn secret<const N: usize>() -> [u64; N] {
    let mut rng = PrivateRng::new();
    core::array::from_fn(|_| rng.next_u64())
}

fn public<const N: usize>() -> [u64; N] {
    let mut rng = PublicRng::new();
    core::array::from_fn(|_| rng.next_u64())
}

/// Ends the path on an error, through the panic handler. Errors depend
/// only on buffer lengths and `r`. BINSEC stops a path at a panic and
/// reports it as secure, so `ct/check-checkct.sh` runs each entry point a
/// second time and fails if any path reaches the panic handler or none
/// reaches [`returned`].
fn ok<T>(result: Result<T, Error>) -> T {
    match result {
        Ok(value) => value,
        Err(_) => panic!(),
    }
}

/// Called by every entry point as its last step: reaching it shows that the
/// entry point returned normally, after the operation succeeded.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn __qc_ring_entry_returned() {
    black_box(());
}

/// Hides `value` from the optimizer and marks the normal return.
fn returned<T>(value: T) {
    black_box(value);
    __qc_ring_entry_returned();
}

#[checkct]
pub fn mul() {
    let (a, b) = (secret::<W>(), secret::<W>());
    let mut out = [0; W];
    let mut scratch = [0; RING.scratch_words()];
    ok(ring().mul(&mut out, &a, &b, &mut scratch));
    returned(out);
}

#[checkct]
pub fn mul_hqc() {
    let (a, b) = (secret::<W_HQC>(), secret::<W_HQC>());
    let mut out = [0; W_HQC];
    let mut scratch = [0; RING_HQC.scratch_words()];
    ok(black_box(RING_HQC).mul(&mut out, &a, &b, &mut scratch));
    returned(out);
}

#[checkct]
pub fn mul_acc() {
    let (a, b, mut out) = (secret::<W>(), secret::<W>(), secret::<W>());
    let mut scratch = [0; RING.scratch_words()];
    ok(ring().mul_acc(&mut out, &a, &b, &mut scratch));
    returned(out);
}

#[checkct]
pub fn mul_vartime() {
    let (a, b) = (secret::<W>(), public::<W>());
    let mut out = [0; W];
    let mut scratch = [0; RING.scratch_words()];
    ok(ring().mul_vartime(&mut out, &a, &b, &mut scratch));
    returned(out);
}

#[checkct]
pub fn mul_vartime_hqc() {
    let (a, b) = (secret::<W_HQC>(), public::<W_HQC>());
    let mut out = [0; W_HQC];
    let mut scratch = [0; RING_HQC.scratch_words()];
    ok(black_box(RING_HQC).mul_vartime(&mut out, &a, &b, &mut scratch));
    returned(out);
}

#[checkct]
pub fn mul_acc_vartime() {
    let (a, b, mut out) = (secret::<W>(), public::<W>(), secret::<W>());
    let mut scratch = [0; RING.scratch_words()];
    ok(ring().mul_acc_vartime(&mut out, &a, &b, &mut scratch));
    returned(out);
}

#[checkct]
pub fn square() {
    let a = secret::<W>();
    let mut out = [0; W];
    ok(ring().square(&mut out, &a));
    returned(out);
}

#[checkct]
pub fn square_n() {
    let a = secret::<W>();
    let mut out = [0; W];
    ok(ring().square_n(&mut out, &a, black_box(77)));
    returned(out);
}

/// The returned flag depends on `a` by design. It is only passed to
/// `black_box`, so the harness itself never branches on it.
#[checkct]
pub fn invert() {
    let a = secret::<W>();
    let mut out = [0; W];
    let mut scratch = [0; RING.invert_scratch_words()];
    let invertible = ok(ring().invert(&mut out, &a, &mut scratch));
    returned((out, invertible));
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
    returned(out);
}

/// Control for `mul_vartime`: its operands swapped, so that the right
/// operand, which must be public, is secret. In a portable build the base
/// case indexes its table by that operand, which must be reported. With the
/// carry-less multiply `mul_vartime` is `mul`, and this must not be.
#[checkct]
pub fn control_secret_b() {
    let (a, b) = (public::<W>(), secret::<W>());
    let mut out = [0; W];
    let mut scratch = [0; RING.scratch_words()];
    ok(ring().mul_vartime(&mut out, &a, &b, &mut scratch));
    returned(out);
}
