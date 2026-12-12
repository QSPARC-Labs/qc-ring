//! Valgrind Memcheck harness for the operations of `Ring`.
//!
//! Secret inputs are marked undefined before each call. Memcheck then
//! reports every conditional branch, conditional move it cannot prove
//! harmless, and memory address that depends on them. The output is marked
//! defined again before it is compared with a reference, so the comparison
//! itself is not reported. Run through `ct/check-memcheck.sh`.
//!
//! `mul_vartime` and `mul_acc_vartime` are run with `a` secret and `b`
//! public, as their contract allows. Run with the argument `control`, the
//! harness instead passes a secret `b` to `mul_vartime`, which breaks that
//! contract: where the portable base case would run, the table base case
//! then indexes its table by secret bits, and Memcheck must report it.
//!
//! After each product the harness ends a Callgrind interval named after it
//! (`mark`), so that a run under Callgrind shows which functions each call
//! ran.

use core::ffi::{c_char, c_void};
use qc_ring::Ring;
use std::ffi::CString;

unsafe extern "C" {
    fn qc_ring_secret(p: *mut c_void, len: usize);
    fn qc_ring_public(p: *mut c_void, len: usize);
    fn qc_ring_mark(label: *const c_char);
}

fn secret(words: &mut [u64]) {
    // SAFETY: the pointer and length describe a live, writable slice; the
    // client request only changes Memcheck's shadow state.
    unsafe { qc_ring_secret(words.as_mut_ptr().cast(), size_of_val(words)) }
}

fn public(words: &mut [u64]) {
    // SAFETY: as in `secret`.
    unsafe { qc_ring_public(words.as_mut_ptr().cast(), size_of_val(words)) }
}

/// Ends the Callgrind interval since the previous mark, naming it `label`
/// (the operation and `r`, both public). Does nothing under Memcheck.
fn mark(label: &str) {
    let label = CString::new(label).expect("no NUL in the label");
    // SAFETY: a NUL-terminated string that outlives the call; the client
    // request only reads it.
    unsafe { qc_ring_mark(label.as_ptr()) }
}

/// Bit-by-bit product mod `x^r - 1` with ordinary branches, on public data.
fn reference(r: usize, a: &[u64], b: &[u64]) -> Vec<u64> {
    let bit = |v: &[u64], i: usize| (v[i / 64] >> (i % 64)) & 1 == 1;
    let mut out = vec![0u64; a.len()];
    for i in (0..r).filter(|&i| bit(a, i)) {
        for j in (0..r).filter(|&j| bit(b, j)) {
            let k = (i + j) % r;
            out[k / 64] ^= 1 << (k % 64);
        }
    }
    out
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("control") {
        control_secret_b();
        return;
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Single word, a partial last word, an exact multiple of 64, several
    // Karatsuba levels, and the HQC-128 length.
    for r in [1, 63, 64, 65, 127, 1000, 4096, 17669] {
        let ring = Ring::new(r).expect("valid r");
        let w = ring.words();
        let mut scratch = vec![0u64; ring.scratch_words()];
        // Dense, all-zero, and sparse second operands.
        let dense: Vec<u64> = (0..w).map(|_| next()).collect();
        let mut sparse = vec![0u64; w];
        for _ in 0..r.min(66) {
            let i = (next() % r as u64) as usize;
            sparse[i / 64] |= 1 << (i % 64);
        }
        for b in [dense, vec![0u64; w], sparse] {
            let mut a: Vec<u64> = (0..w).map(|_| next()).collect();
            let mut b = b;
            let expected = (r <= 4096).then(|| reference(r, &a, &b));
            let mut out = vec![0u64; w];
            secret(&mut a);
            secret(&mut b);
            ring.mul(&mut out, &a, &b, &mut scratch).expect("lengths");
            mark(&format!("mul r={r}"));
            public(&mut out);
            public(&mut a);
            public(&mut b);
            if let Some(expected) = expected {
                assert_eq!(out, expected, "r = {r}");
            }

            // The same product with b public: only a is secret. The
            // dense, all-zero and sparse operands go to a here.
            let (mut a, b) = (b, a);
            let expected = (r <= 4096).then(|| reference(r, &a, &b));
            secret(&mut a);
            ring.mul_vartime(&mut out, &a, &b, &mut scratch)
                .expect("lengths");
            mark(&format!("mul_vartime r={r}"));
            public(&mut out);
            public(&mut a);
            if let Some(expected) = expected {
                assert_eq!(out, expected, "mul_vartime, r = {r}");
            }
        }
        println!("r = {r}: done");
    }
    other_operations(&mut next);
}

/// `mul_acc`, `mul_acc_vartime`, `square`, `square_n`, `invert` and the
/// byte conversions, with every element input secret except the public
/// operand of `mul_acc_vartime`. The exponent of `square_n` is public.
fn other_operations(next: &mut impl FnMut() -> u64) {
    // Small and BIKE-L1 lengths for which inversion is supported, and an
    // even length for the other operations.
    for r in [83, 12323, 4096] {
        let ring = Ring::new(r).expect("valid r");
        let w = ring.words();
        let mut scratch = vec![0u64; ring.invert_scratch_words()];
        let mut a: Vec<u64> = (0..w).map(|_| next()).collect();
        let mut b: Vec<u64> = (0..w).map(|_| next()).collect();
        let mut acc: Vec<u64> = (0..w).map(|_| next()).collect();
        let mut out = vec![0u64; w];
        let mut bytes = vec![0u8; ring.bytes()];

        secret(&mut a);
        secret(&mut b);
        secret(&mut acc);
        ring.mul_acc(&mut acc, &a, &b, &mut scratch)
            .expect("lengths");
        mark(&format!("mul_acc r={r}"));
        // b public for mul_acc_vartime; a and the accumulator stay secret.
        public(&mut b);
        ring.mul_acc_vartime(&mut acc, &a, &b, &mut scratch)
            .expect("lengths");
        mark(&format!("mul_acc_vartime r={r}"));
        secret(&mut b);
        ring.square(&mut out, &a).expect("lengths");
        ring.square_n(&mut out, &a, 77).expect("lengths");
        ring.store_bytes(&mut bytes, &a).expect("lengths");
        ring.load_bytes(&mut out, &bytes).expect("lengths");
        if r != 4096 {
            // Make the weight odd, so that a is almost surely invertible. The
            // returned flag is the only value that may depend on a.
            public(&mut a);
            if r % 64 != 0 {
                a[w - 1] &= (1 << (r % 64)) - 1;
            }
            if a.iter().map(|x| x.count_ones()).sum::<u32>() % 2 == 0 {
                a[0] ^= 1;
            }
            secret(&mut a);
            let invertible = ring.invert(&mut out, &a, &mut scratch).expect("lengths");
            let mut flag = [u64::from(invertible)];
            public(&mut flag);
            assert_eq!(flag[0], 1, "r = {r}: odd weight, expected invertible");
        }
        mark(&format!("other r={r}"));
        println!("r = {r}: other operations done");
    }
}

/// The control: `mul_vartime` with a secret `b`, which its contract
/// forbids. A portable build must be reported in the table base case; a
/// build that runs the carry-less multiply, where `mul_vartime` is `mul`,
/// must not be reported at all.
fn control_secret_b() {
    let ring = Ring::new(1000).expect("valid r");
    let w = ring.words();
    let mut scratch = vec![0u64; ring.scratch_words()];
    let mut a: Vec<u64> = (1..=w as u64).collect();
    let mut b: Vec<u64> = (1..=w as u64).map(|x| x.rotate_left(17)).collect();
    let mut out = vec![0u64; w];
    secret(&mut b);
    ring.mul_vartime(&mut out, &a, &b, &mut scratch)
        .expect("lengths");
    public(&mut out);
    public(&mut a);
    public(&mut b);
    assert_eq!(out, reference(1000, &a, &b), "control");
    println!("control: done");
}
