//! `mul`, `mul_acc`, `mul_vartime` and `mul_acc_vartime` against the naive
//! product, with dirty padding, a dirty output and scratch longer than
//! needed.

#![no_main]

use libfuzzer_sys::fuzz_target;
use qc_ring_fuzz::{Input, SENTINEL, assert_scratch, masked, naive_mul};

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let ring = input.ring();
    let a = input.element(&ring);
    let b = input.element(&ring);
    let acc = input.element(&ring);
    let mut out = input.element(&ring);
    let used = ring.scratch_words();
    let mut scratch = vec![SENTINEL; used + usize::from(input.byte() % 4)];
    let product = naive_mul(&ring, &a, &b);

    ring.mul(&mut out, &a, &b, &mut scratch)
        .expect("lengths are right");
    assert_eq!(out, product, "mul, r = {}", ring.r());
    assert_scratch(&scratch, used);

    // Dirty scratch again, so mul_acc cannot rely on the zeros mul left.
    scratch.fill(SENTINEL);
    let mut sum = acc.clone();
    ring.mul_acc(&mut sum, &a, &b, &mut scratch)
        .expect("lengths are right");
    let expected: Vec<u64> = masked(&ring, &acc)
        .iter()
        .zip(&product)
        .map(|(x, y)| x ^ y)
        .collect();
    assert_eq!(sum, expected, "mul_acc, r = {}", ring.r());
    assert_scratch(&scratch, used);

    // The same products with b as the public operand.
    scratch.fill(SENTINEL);
    out.fill(u64::MAX);
    ring.mul_vartime(&mut out, &a, &b, &mut scratch)
        .expect("lengths are right");
    assert_eq!(out, product, "mul_vartime, r = {}", ring.r());
    assert_scratch(&scratch, used);

    scratch.fill(SENTINEL);
    let mut sum = acc.clone();
    ring.mul_acc_vartime(&mut sum, &a, &b, &mut scratch)
        .expect("lengths are right");
    assert_eq!(sum, expected, "mul_acc_vartime, r = {}", ring.r());
    assert_scratch(&scratch, used);
});
